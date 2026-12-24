// What a tensor holds, read from its shape with the batch first (mirrors telos.desktop_schema).
function dataKind(value) {
  if (!Array.isArray(value?.shape)) return null;
  if (/^(u?int|long)/.test(value.dtype || "")) return "tokens";
  return { 2: "vector", 3: "sequence", 4: "image", 5: "volume" }[value.shape.length] ?? null;
}

// The kind a connection carries, from the latest live check; null when it is not known yet.
function kindOf(ref) {
  if (!ref || !lastReport || activeSubgraph) return null;
  const [id, port] = ref.split(":");
  let value = lastReport.inputs?.[id] ?? lastReport.nodes?.[id];
  if (port !== undefined) value = Array.isArray(value) ? value[Number(port)] : value?.[port];
  return dataKind(value);
}

let kindHelp = {};
const KIND_WORDS = { tokens: "tokens", vector: "a vector", sequence: "a sequence", image: "an image", volume: "a 3D volume" };
const KIND_FIXES = {
  "image>vector": "Add Flatten or Global maximum before it.",
  "image>sequence": "Add Flatten or Reshape before it.",
  "vector>sequence": "Add Unsqueeze or Reshape before it.",
  "vector>image": "Add Reshape before it.",
  "sequence>vector": "Add Mean reduce or Flatten before it.",
  "sequence>image": "Add Reshape before it.",
};

// Why block `op` cannot take what `ref` carries as its first input, or null when it fits.
function misfit(op, ref) {
  const accepts = catalog[op]?.accepts || [];
  const kind = kindOf(ref);
  if (!accepts.length || !kind || accepts.includes(kind)) return null;
  const wanted = accepts.map(k => KIND_WORDS[k]).join(" or ");
  const fix = kind === "tokens" ? "Add an Embedding before it."
    : KIND_FIXES[`${kind}>${accepts[0]}`] || "";
  return `${catalog[op].label} takes ${wanted}, but ${ref.split(":")[0]} gives ${KIND_WORDS[kind]}. ${fix}`.trim();
}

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

function stackDrag(event, label, onDrop, moving, op = moving?.op) {
  if (event.button !== 0 || event.target.closest("input, select, textarea, summary, .stack-action, .stack-link")) return;
  const ghost = element("div", label, "drag-block");
  let target, refused, refusal;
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
    // A block that cannot take what arrives at this spot is refused, and the ghost says why.
    const why = target?.dataset.socket && op && misfit(op, blockSlot(activeGraph(), target.dataset.socket, target.dataset.index).value);
    previous?.classList.remove("drop-here", "cannot-feed");
    refused?.classList.remove("cannot-feed");
    refused = why ? target.closest(".stack-piece") : null;
    refused?.classList.add("cannot-feed");
    refusal = why;
    if (why) target = null;
    target?.classList.add("drop-here");
    ghost.classList.toggle("refused", Boolean(why));
    ghost.textContent = why || (target === $("operator-library") ? "Remove " + label :
      target ? label + " → " + destination : "Drop on an input");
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
    refused?.classList.remove("cannot-feed");
    if (!ghost.isConnected) return;
    ghost.remove();
    if (e.type === "pointercancel") return;
    if (refusal && !target) status(refusal, true);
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

// Redrawing the stack replaces every field, which took the cursor out of the one being typed
// in. The field is found again by its block and its label, with the cursor where it was.
function keepFocus(container, render) {
  const active = document.activeElement;
  const inside = active && container.contains(active) && active.matches("input, textarea, select");
  const block = inside ? active.closest("[data-id]")?.dataset.id : undefined;
  const label = inside ? active.getAttribute("aria-label") : undefined;
  const caret = inside && typeof active.selectionStart === "number" ? [active.selectionStart, active.selectionEnd] : null;
  const result = render();
  if (!inside || !label) return result;
  const again = [...container.querySelectorAll(`[data-id] input, [data-id] textarea, [data-id] select`)]
    .find(el => el.getAttribute("aria-label") === label && el.closest("[data-id]")?.dataset.id === block);
  if (again && again !== document.activeElement) {
    again.focus({ preventScroll: true });
    if (caret && typeof again.setSelectionRange === "function") {
      try { again.setSelectionRange(...caret); } catch {}
    }
  }
  return result;
}

function renderStack(g) {
  const stack = $("block-stack");
  stack.replaceChildren();
  renderGuide(stack, g);
  const sizes = sizesBar(g);
  if (sizes) stack.append(sizes);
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
    const chip = button("", () => wireFrom(id, slot, index), "stack-link");
    chip.append(element("span", label, "stack-link-port"),
      element("span", slot.value ? "from " + slot.value.replace(":", " › ") : "Connect…", "stack-link-source"));
    chip.classList.toggle("is-empty", !slot.value);
    chip.title = slot.value ? `Click, then click the block ${label} should come from` : `Choose where ${label} comes from`;
    const source = () => $("block-stack").querySelector(`.stack-piece[data-id="${CSS.escape(slot.value.split(":")[0])}"]`);
    chip.onpointerenter = () => slot.value && source()?.classList.add("is-source");
    chip.onpointerleave = () => source()?.classList.remove("is-source");
    chip.onpointerdown = event => linkDrag(event, id, slot, index);
    wrap.append(chip);
    row.append(wrap);
  }

  function wireFrom(id, slot, index) {
    pickSource(fittingSources(id, index), ref => { slot.value = ref; });
    for (const piece of $("block-stack").querySelectorAll(".stack-piece")) {
      piece.classList.toggle("can-feed", pickingSource.choices.has(piece.dataset.id));
    }
  }

  for (const [id, input] of Object.entries(g.inputs)) {
    const row = piece(id, "io", "Start with " + id);
    const shape = input.shape?.map(sizeOf).join(" × ") || input.type;
    const description = element("span", g.training?.adapter === "colors" && id === "color"
      ? "Red · Green · Blue" : shape);
    description.title = shape;
    row.append(description);
    const gives = dataKind(lastReport?.inputs?.[id] ?? input);
    if (gives) row.dataset.kind = gives;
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
    if (selected === node.id) queueMicrotask(() => row.isConnected && row.append(blockPeek(node.id)));
    const gives = dataKind(lastReport?.nodes?.[node.id]);
    if (gives && !activeSubgraph) row.dataset.kind = gives;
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
      const linked = sharedName(value);
      if ((typeof value !== "number" && !linked) || key === "max_steps") continue;
      if (linked || key !== "steps") {
        row.append(sizeField(node, key, value, g));
        continue;
      }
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
function linkDrag(event, id, slot, index) {
  if (event.button !== 0) return;
  const choices = new Set(fittingSources(id, index));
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
    else if (over) status(sourceRefusal(id, index, over.dataset.id), true);
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
}

// Sources that may feed input `index` of block `id`: earlier blocks whose data it can take.
function fittingSources(id, index) {
  const op = activeGraph().nodes.find(node => node.id === id)?.op;
  return inputRefs(id).filter(ref => ref && !(op && Number(index) === 0 && misfit(op, ref)));
}

function sourceRefusal(id, index, source) {
  const op = activeGraph().nodes.find(node => node.id === id)?.op;
  if (!inputRefs(id).includes(source)) return `${source} comes after this block, so it cannot feed it.`;
  return (op && Number(index) === 0 && misfit(op, source)) || `${source} cannot feed this input.`;
}

// Peek: the chosen block shows what it makes from one real example, using trained weights when
// this exact Blueprint has them. Results are cached until the graph or its data changes.
const peekCache = new Map();

function peekRequest(id) {
  return {
    source: JSON.stringify(graph, null, 2), action: "peek", node: id, // as Train sends it, so its checkpoint matches
    adapter: $("blueprint-adapter")?.value, dataset: $("blueprint-dataset")?.value.trim(),
    checkpoint: $("blueprint-checkpoint")?.value.trim(),
  };
}

function blockPeek(id) {
  const box = element("div", "", "stack-peek");
  if (activeSubgraph || usesPython(graph) || liveError) return box;
  box.classList.add("is-loading");
  box.setAttribute("aria-live", "polite");
  const request = peekRequest(id);
  const key = JSON.stringify(request);
  if (!peekCache.has(key)) peekCache.set(key, invoke("run_blueprint", { request }).catch(error => ({ error: String(error) })));
  if (peekCache.size > 40) peekCache.delete(peekCache.keys().next().value);
  peekCache.get(key).then(result => {
    box.classList.remove("is-loading");
    if (result.error) return box.replaceChildren(element("p", result.error.replace(/^.*?Error:\s*/, ""), "peek-note"));
    const shown = element("div", "", "peek-row");
    if (result.input?.image || result.input?.text) shown.append(peekPicture(result.input, "peek-input"), element("span", "→", "peek-arrow"));
    shown.append(peekPicture(result.view));
    const words = [result.source, result.trained ? "trained weights" : "untrained weights"];
    const stats = result.view.stats;
    if (stats) words.push(`min ${stats.min} · max ${stats.max} · mean ${stats.mean}`);
    box.replaceChildren(shown, element("p", words.join(" · "), "peek-note"));
  });
  return box;
}

function peekPicture(view, extra = "") {
  const figure = element("figure", "", "peek-figure " + extra);
  if (view.image) {
    // Raw pixels drawn on a canvas; scaled up crisply by CSS.
    const { width, height, rgb } = view.image;
    const canvas = element("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.style.aspectRatio = `${width} / ${height}`;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", view.caption || "Block output");
    const pixels = new ImageData(width, height);
    for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
      pixels.data.set([rgb[i], rgb[i + 1], rgb[i + 2], 255], j);
    }
    canvas.getContext("2d").putImageData(pixels, 0, 0);
    figure.append(canvas);
  } else if (view.show === "values") {
    const bars = element("div", "", "peek-bars");
    const scale = Math.max(...view.values.map(Math.abs)) || 1;
    for (const value of view.values) {
      const bar = element("i");
      // Positive values rise from the middle line, negative ones hang below it.
      bar.style.height = `${(Math.abs(value) / scale * 50).toFixed(1)}%`;
      bar.style.transform = `translateY(${value >= 0 ? -50 : 50}%)`;
      bar.title = String(value);
      bars.append(bar);
    }
    figure.append(bars);
    if (view.total > view.values.length) view.caption = `First ${view.values.length} of ${view.total} numbers`;
  } else if (view.show === "tokens") {
    figure.append(element("code", view.text ?? view.tokens.join(" "), "peek-tokens"));
  }
  if (view.caption) figure.append(element("figcaption", view.caption));
  return figure;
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
  const kind = dataKind(value);
  if (kind) {
    const badge = element("span", "", "stack-kind");
    badge.append(uiIcon("kind-" + kind));
    badge.title = `Gives ${KIND_WORDS[kind]}: ${kindHelp[kind] || ""}`.replace(/: $/, "");
    line.append(badge);
  }
  line.append(element("span", "→ " + formatTensor(value), "stack-shape"));
  const weights = lastReport.node_parameters?.[id];
  if (weights) line.append(element("span", compactCount(weights) + " weights", "stack-weights"));
  return line;
}

// Propagate a width only across shape-preserving blocks and matching inputs.
// Shared sizes: a setting written "$d_model" takes its number from graph.sizes, so changing the
// size once changes every block that uses it. The engine swaps the names in (apply_sizes).
function sharedName(value) {
  return typeof value === "string" && value.startsWith("$") ? value.slice(1) : null;
}

function sizeOf(value) {
  const name = sharedName(value);
  return name ? graph.sizes?.[name] : value;
}

function setSize(name, value) {
  editGraph(() => { graph.sizes = { ...(graph.sizes || {}), [name]: value }; }, true);
}

function sizeField(node, key, value, g) {
  const label = element("label", key.replaceAll("_", " "));
  if (parameterHints[key]) label.title = parameterHints[key];
  const name = sharedName(value);
  const field = element("input");
  field.inputMode = "numeric";
  field.setAttribute("list", "shared-sizes");
  field.setAttribute("aria-label", key.replaceAll("_", " "));
  field.value = name ? String(graph.sizes?.[name] ?? "?") : String(value);
  if (name) {
    // The name sits in front of the number; clicking it gives the block its own number again.
    const pill = button(name, () => editGraph(() => { node.params[key] = graph.sizes?.[name] ?? 1; }, true), "size-pill");
    pill.title = `Shared size. Changing ${graph.sizes?.[name]} here changes every block that uses ${name}. Click the name to give this block its own number.`;
    label.classList.add("is-linked");
    label.append(pill);
  }
  field.onchange = () => {
    const typed = field.value.trim().replace(/^\$/, "");
    if (Object.hasOwn(graph.sizes || {}, typed)) {
      return editGraph(() => { node.params[key] = "$" + typed; }, true);
    }
    const number = Number(typed);
    if (typed === "" || !Number.isFinite(number)) {
      field.value = name ? String(graph.sizes?.[name]) : String(value);
      return status("Enter a number, or the name of a shared size.", true);
    }
    if (name) return setSize(name, number);
    editGraph(() => {
      node.params[key] = number;
      if (key === "out_channels" || key === "out_features") matchWidths(g, node.id, key.replace("out_", "in_"), value, number);
    }, true);
  };
  label.append(field);
  return label;
}

// Settings that hold a size worth sharing: widths, channels and head counts.
const SHAREABLE = /features|_dim$|^dim$|channels|normalized_shape|num_heads|embedding_dim|hidden/;

function sizeSuggestion(g) {
  const uses = new Map();
  for (const node of g.nodes) {
    for (const [key, value] of Object.entries(node.params || {})) {
      if (typeof value !== "number" || !Number.isInteger(value) || value < 2 || !SHAREABLE.test(key)) continue;
      const family = /heads/.test(key) ? "heads" : /channels/.test(key) ? "channels" : "width";
      const entry = uses.get(family + value) || { value, family, places: [] };
      entry.places.push([node, key]);
      uses.set(family + value, entry);
    }
  }
  // An input's last size (its width or channels) usually means the same thing.
  for (const [id, input] of Object.entries(g.inputs)) {
    const shape = input.shape || [];
    const index = shape.length >= 4 ? 1 : shape.length - 1;
    const entry = uses.get((shape.length >= 4 ? "channels" : "width") + shape[index]);
    if (index > 0 && entry) entry.places.push([input, "shape", index]);
  }
  const best = [...uses.values()].filter(entry => entry.places.length >= 3).sort((a, b) => b.places.length - a.places.length)[0];
  if (!best) return null;
  const language = g.nodes.some(node => ["attention", "embedding", "cross_attention"].includes(node.op));
  const base = { heads: "n_heads", channels: "channels", width: language ? "d_model" : "width" }[best.family];
  let name = base;
  for (let n = 2; Object.hasOwn(graph.sizes || {}, name); n++) name = base + "_" + n;
  return { ...best, name };
}

function sizesBar(g) {
  const sizes = graph.sizes || {};
  const suggestion = sizeSuggestion(g);
  if (!Object.keys(sizes).length && !suggestion) return null;
  const bar = element("section", "", "sizes-bar");
  bar.setAttribute("aria-label", "Shared sizes");
  bar.append(element("strong", "Shared sizes"));
  const names = element("datalist");
  names.id = "shared-sizes";
  for (const [name, value] of Object.entries(sizes)) {
    names.append(new Option(String(value) + " · " + name, name));
    const used = countUses(name);
    const chip = element("label", "", "size-chip");
    chip.title = `${name} is used by ${used} setting${used === 1 ? "" : "s"}. Change it here to change them all.`;
    const input = element("input");
    input.inputMode = "numeric";
    input.value = String(value);
    input.setAttribute("aria-label", name);
    input.onchange = () => {
      const number = Number(input.value);
      if (!Number.isInteger(number) || number < 1) { input.value = String(value); return status("A shared size is a whole number above zero.", true); }
      setSize(name, number);
    };
    chip.append(element("span", name), input);
    if (!used) chip.append(iconOnly(button("", () => editGraph(() => {
      const { [name]: _, ...rest } = graph.sizes;
      graph.sizes = rest;
    }, true), "size-remove"), "x", "Remove " + name));
    bar.append(chip);
  }
  if (suggestion) {
    const offer = button("", () => editGraph(() => {
      graph.sizes = { ...(graph.sizes || {}), [suggestion.name]: suggestion.value };
      for (const [owner, key, index] of suggestion.places) {
        if (key === "shape") owner.shape[index] = "$" + suggestion.name;
        else owner.params[key] = "$" + suggestion.name;
      }
    }, true), "size-offer");
    offer.append(element("span", `${suggestion.value} is used in ${suggestion.places.length} places`), element("strong", "Share as " + suggestion.name));
    bar.append(offer);
  }
  bar.append(names);
  return bar;
}

function countUses(name) {
  const all = [graph, ...Object.values(graph.subgraphs || {})];
  const mark = "$" + name;
  return all.reduce((sum, spec) => sum
    + (spec.nodes || []).reduce((n, node) => n + Object.values(node.params || {}).filter(value => value === mark).length, 0)
    + Object.values(spec.inputs || {}).reduce((n, input) => n + (input.shape || []).filter(dim => dim === mark).length, 0), 0);
}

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

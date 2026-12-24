// The Playground: one conversation sent to up to three models, each answering in its own column.
// A Python worker keeps the models loaded, so after the first reply the next ones start at once.
const PLAYGROUND_MODELS = 3;
const playgroundReplies = new Map(); // request id -> { column, turn }
let playgroundChannel;

function playgroundState() {
  const tab = browserTabs.find(item => item.id === currentTab);
  tab.playground ??= { columns: [], temperature: 0.7, length: 256 };
  return tab.playground;
}

const playgroundUsable = item => item.kind === "checkpoint" && causal(item);
const libraryLoaded = () => libraryScanned > 0;
const playgroundItem = path => libraryItems.find(item => item.path === absolutePath(path));
const playgroundName = path => libraryItems.find(item => item.path === absolutePath(path))?.name
  || path.split(/[\\/]/).filter(Boolean).pop() || path;

function listenToPlayground() {
  if (playgroundChannel) return;
  playgroundChannel = new window.__TAURI__.core.Channel();
  playgroundChannel.onmessage = playgroundEvent;
  void invoke("playground_listen", { onEvent: playgroundChannel });
}

function sendToPlayground(request) {
  listenToPlayground();
  return invoke("playground_send", { request }).catch(error => {
    const reply = playgroundReplies.get(request.id);
    if (reply) playgroundEvent({ id: request.id, event: "error", message: String(error) });
  });
}

function playgroundEvent(event) {
  if (event.event === "ended") {
    // The worker stopped (a crash or out of memory): every open reply says so, and the next message restarts it.
    for (const id of [...playgroundReplies.keys()]) playgroundEvent({ id, event: "error", message: "The model worker stopped. Send again to restart it." });
    return;
  }
  const reply = playgroundReplies.get(event.id);
  if (!reply) return;
  const { column, turn } = reply;
  if (reply.describe) {
    // Reading a model just added: until it answers, the column shows neither a mode nor first messages,
    // since both depend on whether the model chats.
    if (event.event === "loading") column.reading = "Loading the model…";
    else if (event.event === "ready" || event.event === "error") {
      playgroundReplies.delete(event.id);
      if (column.chat === undefined) column.chat = event.event === "ready" ? event.chat : null;
      if (event.event === "error") column.readError = event.message;
    }
    if (activeView === "Playground") paintPlayground(playgroundState());
    return;
  }
  if (event.event === "loading") turn.status = "Loading the model…";
  else if (event.event === "ready") {
    turn.status = turn.text ? "" : "Thinking…";
    if (column.chat === undefined) {
      column.chat = event.chat;
      // The switch in the column's header follows what the model turned out to be.
      if (activeView === "Playground") paintPlayground(playgroundState());
    }
  } else if (event.event === "text") { turn.text += event.text; turn.status = ""; }
  else if (event.event === "error") { turn.error = event.message; turn.done = true; }
  else if (event.event === "done") {
    turn.done = true;
    turn.status = "";
    turn.stats = event;
  }
  if (turn.done) playgroundReplies.delete(event.id);
  if (activeView !== "Playground") return;
  // When the last reply ends, the controls locked while answering come back.
  if (turn.done && !playgroundBusy()) paintPlayground(playgroundState());
  else paintPlaygroundColumn(column);
}

function addPlaygroundModel(path) {
  playgroundState().adding = false;
  const state = playgroundState();
  path = path && absolutePath(checkpointFolder(path));
  if (!path || state.columns.some(column => column.path === path) || state.columns.length >= PLAYGROUND_MODELS) return;
  // A model added mid-conversation starts from the same messages the others were sent.
  const asked = state.columns[0]?.turns.map(turn => ({ user: turn.user, text: "", done: true, skipped: true })) ?? [];
  const column = { path, turns: asked, chat: undefined, mode: "auto" };
  state.columns.push(column);
  const id = "describe-" + crypto.randomUUID();
  playgroundReplies.set(id, { column, turn: { text: "", status: "" }, describe: true });
  void sendToPlayground({ action: "describe", id, model: column.path });
  showPlayground();
}

function openPlayground(path) {
  openBrowserTab("Playground");
  addPlaygroundModel(path);
  showPlayground();
}

// Whether the model has said if it chats. Until then the column cannot offer the right mode.
const playgroundKnown = column => column.chat !== undefined || column.mode !== "auto";

function columnMode(column) {
  return column.mode === "auto" ? (column.chat === false ? "continue" : "chat") : column.mode;
}

function messagesFor(column, latest) {
  // Continue mode gives the model only the latest text; chat mode the whole conversation.
  const history = column.turns.filter(turn => turn.done && !turn.error && !turn.skipped)
    .flatMap(turn => [{ role: "user", content: turn.user }, { role: "assistant", content: turn.text }]);
  return [...history, { role: "user", content: latest }];
}

function sendPlaygroundMessage(text) {
  const state = playgroundState();
  if (!text.trim() || !state.columns.length || playgroundBusy() || !state.columns.every(playgroundKnown)) return;
  for (const column of state.columns) {
    const turn = { user: text, text: "", status: "Sending…", done: false };
    const id = crypto.randomUUID();
    turn.id = id;
    const messages = messagesFor(column, text);
    column.turns.push(turn);
    playgroundReplies.set(id, { column, turn });
    void sendToPlayground({ action: "send", id, model: column.path, messages, mode: columnMode(column),
      temperature: state.temperature, max_new_tokens: state.length });
  }
  $("playground-input").value = "";
  showPlayground();
}

// Sends a message the column joined too late for, to that column alone, with the turns before it.
function askPlaygroundAgain(column, turn) {
  const state = playgroundState();
  if (playgroundBusy() || !playgroundKnown(column)) return;
  const text = turn.user;
  const index = column.turns.indexOf(turn);
  const earlier = column.turns.slice(0, index);
  const reply = { user: text, text: "", status: "Sending…", done: false, id: crypto.randomUUID() };
  column.turns[index] = reply;
  playgroundReplies.set(reply.id, { column, turn: reply });
  const history = earlier.filter(item => item.done && !item.error && !item.skipped)
    .flatMap(item => [{ role: "user", content: item.user }, { role: "assistant", content: item.text }]);
  void sendToPlayground({ action: "send", id: reply.id, model: column.path, messages: [...history, { role: "user", content: text }],
    mode: columnMode(column), temperature: state.temperature, max_new_tokens: state.length });
  showPlayground();
}

function playgroundBusy() {
  return playgroundState().columns.some(column => column.turns.some(turn => !turn.done));
}

function stopPlayground() {
  for (const column of playgroundState().columns)
    for (const turn of column.turns) if (!turn.done && turn.id) void sendToPlayground({ action: "stop", id: turn.id });
}

function syncPlaygroundComposer() {
  if (activeView !== "Playground") return;
  const state = playgroundState(), busy = playgroundBusy();
  const reading = state.columns.some(column => !playgroundKnown(column));
  $("playground-send").hidden = busy;
  $("playground-stop").hidden = !busy;
  $("playground-send").disabled = !state.columns.length || reading;
  $("playground-input").placeholder = reading ? "Reading the model…" : state.columns.length
    ? (state.columns.every(column => columnMode(column) === "continue") ? "Start some text for the model to carry on…" : "Write a message…")
    : "Add a model to start";
  $("playground-clear").disabled = busy || !state.columns.some(column => column.turns.length);
}

function playgroundStats(stats) {
  if (!stats) return "";
  const parts = [`${stats.tokens} tokens`, `${stats.seconds}s`];
  if (stats.per_second) parts.push(`${stats.per_second} tokens/s`);
  if (stats.finish === "length") parts.push("hit the length limit");
  if (stats.finish === "stopped") parts.push("stopped");
  return parts.join(" · ");
}

function paintPlaygroundColumn(column) {
  const node = $("playground-columns").querySelector(`[data-path="${CSS.escape(column.path)}"] .playground-thread`);
  if (!node) return;
  const atBottom = node.scrollHeight - node.scrollTop - node.clientHeight < 40;
  node.replaceChildren(...(column.turns.length ? column.turns.flatMap(turn => {
    const asked = element("div", turn.user, "playground-message user");
    if (turn.skipped) {
      // The newest message it missed can be asked again, so its answer sits beside the others'.
      if (turn !== column.turns.findLast(item => item.skipped) || column.turns.at(-1) !== turn)
        return [asked, element("p", "Added after this message", "playground-note")];
      const again = button("Ask it this message", () => askPlaygroundAgain(column, turn), "playground-starter");
      again.type = "button";
      again.disabled = playgroundBusy() || !playgroundKnown(column);
      const note = element("div", "", "playground-note playground-again");
      note.append(element("span", "Added after this message. "), again);
      return [asked, note];
    }
    const answer = element("div", "", "playground-message model");
    const continuing = columnMode(column) === "continue";
    if (turn.error) answer.append(element("p", explainFailure(turn.error), "playground-error"));
    else {
      const text = element("div", "", "playground-text");
      if (continuing) text.append(element("span", turn.user, "playground-prompt"));
      text.append(document.createTextNode(turn.text));
      if (!turn.done) text.append(element("span", "", "playground-caret"));
      answer.append(text);
    }
    if (turn.status) answer.append(element("p", turn.status, "playground-note"));
    if (turn.stats) answer.append(element("p", playgroundStats(turn.stats), "playground-note"));
    return continuing ? [answer] : [asked, answer];
  }) : [playgroundStarter(column)]));
  if (atBottom) node.scrollTop = node.scrollHeight;
}

// Something to try in an empty conversation: one click puts it in the message box.
const PLAYGROUND_STARTERS = {
  chat: ["Tell me a short story about a robot.", "What is the capital of France?", "Explain rain to a child.", "Write a haiku about coffee."],
  continue: ["Once upon a time", "The best way to learn is", "def add(a, b):", "Dear diary, today"],
};
function playgroundStarter(column) {
  const empty = element("div", "", "playground-empty");
  if (!playgroundKnown(column)) {
    empty.append(element("p", column.reading || "Reading this model…", "playground-reading"));
    return empty;
  }
  const mode = columnMode(column);
  // When nothing here is more than a toy, say so before the first reply, and where a better one comes from.
  const usable = libraryItems.filter(playgroundUsable);
  if (usable.length && !usable.some(item => ["real", "unknown"].includes(modelGrade(item, libraryItems)))) {
    const note = element("div", "", "playground-toys");
    note.append(element("p", "Every model here is small or barely trained, so its replies will be rough. "
      + "That is what early training looks like. For a model that writes well, train for longer or get one from Hugging Face."));
    const hub = button("Get a model from Hugging Face", () => {
      const state = playgroundState();
      state.adding = true;
      state.source = "hub";
      showPlayground();
    });
    hub.type = "button";
    hub.prepend(uiIcon("cloud"));
    note.append(hub);
    empty.append(note);
  }
  if (column.readError) empty.append(element("p", explainFailure(column.readError), "playground-error"));
  empty.append(element("p", mode === "continue"
    ? "This model carries on text. Start a sentence and it writes what comes next."
    : "Send a message to start, or try one of these."));
  const list = element("div", "", "playground-starters");
  for (const text of PLAYGROUND_STARTERS[mode]) {
    const pick = button(text, () => {
      const input = $("playground-input");
      input.value = text;
      input.focus();
    }, "playground-starter");
    pick.type = "button";
    list.append(pick);
  }
  empty.append(list);
  return empty;
}

function playgroundColumn(column) {
  const state = playgroundState();
  const card = element("section", "", "playground-column");
  card.dataset.path = column.path;
  const head = element("header", "", "playground-head");
  const title = element("div", "", "playground-title");
  const icon = element("span", "", "picker-icon");
  icon.append(uiIcon("layers"));
  // Under its name, where it came from and what to expect, so a toy's reply is not taken for the app failing.
  const named = element("div", "", "playground-name");
  named.append(element("strong", playgroundName(column.path)));
  const about = modelAbout(playgroundItem(column.path), libraryItems);
  if (about.text) {
    const line = element("span", about.text, "playground-about " + about.grade);
    line.title = about.text;
    named.append(line);
  }
  title.append(icon, named);
  title.title = column.path;
  // Chat answers turn by turn; Continue carries on the text. The model's own format picks the first.
  const mode = element("div", "", "device-options playground-mode");
  mode.setAttribute("role", "group");
  mode.setAttribute("aria-label", "How this model answers");
  for (const [key, label] of [["chat", "Chat"], ["continue", "Continue text"]]) {
    const option = button(label, () => { column.mode = key; showPlayground(); });
    option.setAttribute("aria-pressed", String(columnMode(column) === key));
    option.disabled = playgroundBusy();
    mode.append(option);
  }
  mode.hidden = !playgroundKnown(column);
  const remove = button("", () => {
    stopPlayground();
    state.columns.splice(state.columns.indexOf(column), 1);
    showPlayground();
  }, "playground-remove");
  remove.setAttribute("aria-label", "Remove " + playgroundName(column.path));
  remove.append(uiIcon("x"));
  head.append(title, mode, remove);
  const thread = element("div", "", "playground-thread");
  thread.setAttribute("aria-live", "polite");
  card.append(head, thread);
  return card;
}

function playgroundAdder(state) {
  const used = new Set(state.columns.map(column => column.path));
  const choices = libraryItems.filter(item => playgroundUsable(item) && !used.has(item.path));
  const card = element("section", "", "playground-column playground-add");
  const first = !state.columns.length;
  const head = element("div", "", "playground-add-head");
  head.append(element("strong", first ? "Choose a model to talk to" : "Compare with another model"));
  if (!first) {
    const close = button("", () => { state.adding = false; showPlayground(); }, "playground-remove");
    close.type = "button";
    close.setAttribute("aria-label", "Close");
    close.append(uiIcon("x"));
    head.append(close);
  }
  card.append(head);
  card.append(element("p", first ? "Any model you trained, fine-tuned or downloaded." : "It gets the same messages, and answers beside the others.", "training-hint"));
  // Library or Hugging Face, as in every model picker.
  const sources = element("div", "", "device-options picker-sources");
  sources.setAttribute("role", "group");
  sources.setAttribute("aria-label", "Where the model comes from");
  // Until the Library has loaded, an empty list does not mean there is nothing in it.
  if (!state.source && libraryLoaded()) state.source = choices.length ? "library" : "hub";
  for (const [key, label] of [["library", "In your Library"], ["hub", "From Hugging Face"]]) {
    const option = button(label, () => { state.source = key; showPlayground(); });
    option.setAttribute("aria-pressed", String(state.source === key));
    sources.append(option);
  }
  card.append(sources);
  if (state.source === "hub") {
    state.finder ??= hubModelFinder(path => { state.source = "library"; addPlaygroundModel(path); });
    card.append(state.finder);
    return card;
  }
  const list = element("div", "", "playground-choices");
  for (const item of choices.slice(0, 6)) {
    const pick = button("", () => addPlaygroundModel(item.path), "picker-item");
    const icon = element("span", "", "picker-icon");
    icon.append(uiIcon(LIBRARY_ICONS[item.kind] || "layers"));
    const text = element("span", "", "picker-text");
    text.append(element("strong", item.name), element("span", libraryMeta(item), "picker-meta"));
    pick.append(icon, text);
    list.append(pick);
  }
  if (!choices.length) list.append(element("p", first ? "There is no model to talk to yet. Get one from Hugging Face, train one in Training, or browse for one." : "Every model in the Library is already here.", "picker-empty"));
  const browse = button("Browse…", async () => {
    const path = await invoke("pick_tool_path", { folder: true }).catch(() => null);
    if (path) addPlaygroundModel(path);
  });
  browse.prepend(uiIcon("folder"));
  card.append(list, browse);
  return card;
}

function playgroundSettings(state) {
  const temperature = element("label", "", "playground-setting");
  const slider = element("input");
  slider.type = "range"; slider.min = "0"; slider.max = "1.5"; slider.step = "0.1";
  slider.value = String(state.temperature);
  const said = element("span", "", "playground-value");
  const word = value => value === 0 ? "Always the same" : value < 0.5 ? "Focused" : value <= 1 ? "Balanced" : "Adventurous";
  const sync = () => { state.temperature = Number(slider.value); said.textContent = word(state.temperature); };
  slider.addEventListener("input", sync);
  slider.setAttribute("aria-label", "Creativity");
  sync();
  temperature.append(element("span", "Creativity"), slider, said);
  const length = element("label", "", "playground-setting");
  const pick = element("select");
  for (const [value, label] of [[64, "Short"], [256, "Medium"], [1024, "Long"]]) {
    const option = element("option", label);
    option.value = String(value);
    option.selected = state.length === value;
    pick.append(option);
  }
  pick.addEventListener("change", () => { state.length = Number(pick.value); });
  pick.setAttribute("aria-label", "Reply length");
  length.append(element("span", "Reply length"), pick);
  return [temperature, length];
}

function showPlayground() {
  if (activeView !== "Playground") return;
  const state = playgroundState();
  void loadLibrary().then(() => {
    // The best trained model is ready to talk to the first time, without a choice: never a test model
    // with random weights when there is another, so the first reply is the best this Library can give.
    if (!state.columns.length && !state.seeded) {
      state.seeded = true;
      const best = bestModel(libraryItems, playgroundUsable);
      if (best) { addPlaygroundModel(best.path); return; }
    }
    paintPlayground(state);
  }).catch(() => paintPlayground(state));
  paintPlayground(state);
}

function paintPlayground(state) {
  if (activeView !== "Playground") return;
  const columns = state.columns.map(playgroundColumn);
  // One model gets the whole width. Compare opens a narrow column for choosing another.
  const room = state.columns.length < PLAYGROUND_MODELS;
  const adding = room && (!state.columns.length || state.adding);
  if (adding) columns.push(playgroundAdder(state));
  const compare = $("playground-browse");
  compare.hidden = !state.columns.length || !room || state.adding;
  compare.disabled = playgroundBusy();
  $("playground-columns").replaceChildren(...columns);
  $("playground-columns").dataset.count = String(state.columns.length || 1);
  // While choosing another, the conversations share the room and the chooser is a narrow column.
  $("playground-view").classList.toggle("solo", state.columns.length === 1 && !adding);
  $("playground-columns").style.gridTemplateColumns = state.columns.length && adding
    ? `repeat(${state.columns.length}, minmax(0, 1fr)) 320px` : "";
  state.columns.forEach(paintPlaygroundColumn);
  $("playground-settings").replaceChildren(...playgroundSettings(state));
  syncPlaygroundComposer();
}

$("playground-composer").addEventListener("submit", event => {
  event.preventDefault();
  sendPlaygroundMessage($("playground-input").value);
});
$("playground-input").addEventListener("keydown", event => {
  // Enter sends; Shift+Enter starts a new line.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    sendPlaygroundMessage($("playground-input").value);
  }
});
$("playground-stop").addEventListener("click", stopPlayground);
$("playground-browse").addEventListener("click", () => {
  playgroundState().adding = true;
  showPlayground();
});
$("playground-clear").addEventListener("click", () => {
  for (const column of playgroundState().columns) column.turns = [];
  showPlayground();
  $("playground-input").focus();
});

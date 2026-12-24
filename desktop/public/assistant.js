// Conversations follow the actual tab object, including when it is reordered.
const conversations = new WeakMap();
const editableResearchFields = {
  project: ["steps", "accumulation"],
  pretrain: ["mlx-log-every", "warmup-steps", "max-steps"],
  posttrain: ["max-steps"], generate: ["max-new-tokens"], eval: ["max-tasks"], bench: ["duration"]
};

function assistantTarget() {
  const tab = browserTabs.find(t => t.id === currentTab);
  if (!tab) return;
  const state = currentTaskState();
  const tool = state ? activeTool : undefined;
  const fields = {};
  for (const spec of desktopTools[tool]?.fields || []) {
    if (spec.choices.length || spec.kind === "number") {
      const el = $("task-input-" + spec.key);
      if (el && !el.disabled) fields[spec.key] = el.value;
    }
  }
  // Each compute draft shares the task object, but Desktop logs belong to local runs.
  const compute = state?.compute?.provider || "";
  const run = compute ? undefined : state?.run;
  if (compute) fields.hardware = "cuda";
  const context = { view: activeView, tool, fields, status: run?.status };
  if (compute) context.compute = compute;
  if (tool === "project" && state.fields.source) {
    context.operators = JSON.parse(state.fields.source).nodes.slice(0, 80).map(n => n.op);
  }
  if (activeView === "Blueprints" && graph) {
    context.operators = activeGraph().nodes.map(n => n.op).slice(0, 80);
    context.parameters = lastReport?.parameters;
  }
  if (["Accounts", "Endpoints"].includes(activeView)) context.connected = Boolean(hostingSession);
  return { tab, state, tool, context, compute, run: run?.log, output: run?.output, settings: JSON.stringify([state?.fields, state?.compute?.image, state?.compute?.volume]) };
}

function reviewEdit(target, proposal, answer, conversation) {
  const { key, value } = proposal;
  if (!editableResearchFields[target.tool]?.includes(key) || !/^[1-9]\d{0,6}$/.test(value)) return;
  const spec = desktopTools[target.tool].fields.find(f => f.key === key);
  if (!spec || spec.kind !== "number") return;
  const previous = target.context.fields[key];
  const review = element("div", "", "assistant-edit");
  const feedback = element("p");
  const finish = text => {
    feedback.textContent = text;
    review.replaceChildren(feedback);
    conversation.pending = null;
  };
  conversation.pending = { finish, key };
  const apply = button("Apply to " + target.context.view, () => {
    const now = assistantTarget();
    if (!now || now.tab !== target.tab || now.tool !== target.tool || now.state !== target.state ||
        now.compute !== target.compute || now.settings !== target.settings || now.run !== target.run || now.context.fields[key] !== previous) {
      finish("Context changed. Ask again to review a fresh suggestion.");
      return;
    }
    const input = $("task-input-" + key);
    if (!input || input.disabled) {
      finish("This setting is unavailable. Ask again after checking the form.");
      return;
    }
    const section = input.closest("details");
    if (section) section.open = true;
    input.value = value;
    input.dispatchEvent(new Event("input", { bubbles: true }));
    finish("Applied to the form. Takes effect on the next run.");
    (input.parentElement.querySelector(".device-options [aria-pressed=true]") ?? input).focus();
    researchContext();
  }, "accent");
  review.append(element("strong", spec.label),
    element("p", (previous || "Default") + " → " + value + " · next run only"),
    apply, button("Dismiss", () => finish("Dismissed. No change.")));
  answer.append(review);
}

const agentProviders = new Set(["Codex ACP", "agy ACP", "Codex CLI", "Claude CLI", "Gemini CLI"]);
const researchProviders = [...agentProviders, "OpenAI", "Anthropic", "Gemini", "OpenRouter", "Groq", "DeepSeek"];
const assistantKeys = new Set();
const assistantModels = new Map();

function providerPicker() {
  const container = element("div", "", "assistant-bar-wrap");

  // Single compact top bar: Provider settings trigger + Model picker/input + Refresh
  const bar = element("div", "", "assistant-model-bar");
  const providerBtn = button("", () => {
    drawer.hidden = !drawer.hidden;
    providerBtn.setAttribute("aria-expanded", String(!drawer.hidden));
  }, "provider-pill");
  providerBtn.setAttribute("aria-haspopup", "true");
  providerBtn.setAttribute("aria-expanded", "false");
  providerBtn.title = "Change provider or session key";
  const providerLabel = element("span", researchProviders[0]);
  const authDot = element("i", "", "auth-dot");
  authDot.setAttribute("aria-hidden", "true");
  providerBtn.append(authDot, providerLabel, uiIcon("settings"));

  const modelInput = element("input", undefined, "model-inline-input");
  modelInput.placeholder = "Model ID…";
  modelInput.setAttribute("aria-label", "Model ID");
  modelInput.autocomplete = "off";

  const choices = element("select");
  choices.setAttribute("aria-label", "Agent model");

  const loadBtn = button("Load models", () => loadModels(), "model-load-btn");
  const refreshBtn = button("", () => loadModels(), "icon-btn model-refresh-btn");
  refreshBtn.append(uiIcon("refresh"));
  refreshBtn.title = "Refresh agent models";
  refreshBtn.setAttribute("aria-label", "Refresh agent models");

  bar.append(providerBtn, choices, modelInput, loadBtn, refreshBtn);

  // Deliberate connection & key management drawer (no repeated active model)
  const drawer = element("div", "", "assistant-provider");
  drawer.hidden = true;

  const providerField = element("label", "Provider", "provider-field");
  const provider = element("select");
  provider.setAttribute("aria-label", "Research provider");
  for (const name of researchProviders) {
    const option = element("option", name);
    option.value = name;
    provider.append(option);
  }
  providerField.append(provider);

  const keyRow = element("div", "", "provider-key-row");
  const key = element("input");
  key.type = "password";
  key.autocomplete = "off";
  key.setAttribute("aria-label", "Provider API key");
  key.placeholder = "API key · this session only";
  const save = button("Use key", () => changeKey(false), "accent");
  const forget = button("Forget session key", () => changeKey(true));
  keyRow.append(key, save, forget);

  const status = element("small", "", "provider-status");
  status.setAttribute("role", "status");
  const catalogs = new Map();

  async function changeKey(remove) {
    const name = provider.value;
    const value = key.value.trim();
    if (!remove && !value) return key.focus();
    key.value = "";
    try {
      await invoke("set_assistant_key", { provider: name, key: remove ? "" : value });
      if (remove) assistantKeys.delete(name);
      else assistantKeys.add(name);
      render();
      if (!remove && assistantModels.get(name)) {
        drawer.hidden = true;
        providerBtn.setAttribute("aria-expanded", "false");
      }
      refreshResearch();
    } catch { status.textContent = "Could not update the session key."; }
  }

  async function loadModels() {
    const name = provider.value;
    loadBtn.disabled = refreshBtn.disabled = true;
    loadBtn.textContent = "Connecting…";
    choices.dataset.loading = "true";
    delete choices.dataset.error;
    refreshSelect(choices);
    status.textContent = "Checking agent capabilities…";
    try {
      const result = await invoke("ask_research", { request: { provider: name, listModels: true } });
      if (result.error || !result.models?.length) throw Error(result.error || "No models available.");
      catalogs.set(name, result);
      const last = assistantModels.get(name);
      assistantModels.set(name, result.models.includes(last) ? last :
        result.models.includes(result.current) ? result.current : result.models[0]);
      if (name === provider.value) {
        delete choices.dataset.loading;
        render();
        refreshResearch();
      }
    } catch (error) {
      if (name === provider.value) {
        delete choices.dataset.loading;
        choices.dataset.error = String(error);
        refreshSelect(choices);
        status.textContent = String(error);
        drawer.hidden = false;
        providerBtn.setAttribute("aria-expanded", "true");
      }
    } finally {
      loadBtn.disabled = refreshBtn.disabled = false;
      loadBtn.textContent = "Load models";
    }
  }

  choices.onchange = () => {
    assistantModels.set(provider.value, choices.value);
    refreshResearch();
  };

  const inlineNotice = element("small", "", "assistant-inline-status");

  function render() {
    const name = provider.value;
    const agent = agentProviders.has(name);
    const acp = name.endsWith(" ACP");
    const catalog = catalogs.get(name);
    const configured = assistantKeys.has(name);
    const hasModel = Boolean(assistantModels.get(name));

    providerLabel.textContent = name;
    const ready = (agent || configured) && hasModel;
    authDot.classList.toggle("is-ready", ready);
    authDot.classList.toggle("is-warn", !ready);

    key.hidden = save.hidden = agent || configured;
    forget.hidden = agent || !configured;
    keyRow.hidden = agent;

    modelInput.hidden = acp;
    loadBtn.hidden = !acp || Boolean(catalog);
    refreshBtn.hidden = !acp || !catalog;
    choices.hidden = !acp || !catalog;

    if (catalog) {
      choices.replaceChildren(...catalog.models.map(id => {
        const opt = element("option", id);
        opt.value = id;
        return opt;
      }));
      choices.value = assistantModels.get(name) || catalog.models[0] || "";
    }
    refreshSelect(choices);
    refreshSelect(provider);

    const auth = agent
      ? `Agent sign-in (${name === "agy ACP" ? "plan" : "read-only"}).`
      : configured ? "Session key active." : "Session key required.";
    status.textContent = `${auth} Usage is billed by the provider, separate from Desktop job limits.`;

    inlineNotice.textContent = (!agent && !configured)
      ? "Add a session API key in provider settings to send."
      : "";
    inlineNotice.hidden = !inlineNotice.textContent;
  }

  provider.onchange = () => {
    key.value = "";
    modelInput.value = assistantModels.get(provider.value) || "";
    delete choices.dataset.error;
    render();
    // Auto-open key drawer for unconfigured BYOK providers
    if (!agentProviders.has(provider.value) && !assistantKeys.has(provider.value)) {
      drawer.hidden = false;
      providerBtn.setAttribute("aria-expanded", "true");
    }
    refreshResearch();
  };

  modelInput.onchange = () => {
    assistantModels.set(provider.value, modelInput.value.trim());
    render();
    refreshResearch();
  };
  modelInput.onkeydown = event => {
    if (event.key === "Enter") {
      event.preventDefault();
      modelInput.blur();
    }
  };

  drawer.append(providerField, keyRow, status);
  container.append(bar, inlineNotice, drawer);

  enhanceSelect(provider, { compact: true });
  enhanceSelect(choices, { compact: true, emptyText: "No models loaded" });
  render();

  return { box: container, provider, model: modelInput, drawer, providerBtn, render };
}

function questionIdeas(view) {
  switch (view) {
    case "Blueprints": return ["Walk me through these blocks", "Which block should I add next?", "Explain training loss in simple terms"];
    case "Training": return ["Check my training settings", "How should I choose a batch size?", "Investigate a loss spike"];
    case "Datasets": return ["How should I prepare my data?", "How can I spot bad examples?"];
    case "Evaluation": return ["Which metric fits my task?", "How do I check for overfitting?"];
    case "Serve": return ["Explain these server settings", "How can I test my endpoint?"];
    case "Benchmarks": return ["How can I compare two runs fairly?", "What affects tokens per second?"];
    case "Playground": return ["What does temperature change?", "How can I reduce repetition?"];
    default: return ["Explain these settings", "What should I check first?"];
  }
}

function conversationView(owner, provider, model) {
  const root = element("div", "", "conversation");
  const thread = element("div", "", "assistant-thread");
  thread.setAttribute("aria-live", "polite");
  const form = element("form");
  const input = element("textarea");
  input.placeholder = "Ask about this tab…";
  input.setAttribute("aria-label", "Ask the research assistant");
  input.maxLength = 1600;
  input.rows = 3;
  const send = element("button", "", "accent");
  send.title = "Send to " + provider;
  send.setAttribute("aria-label", send.title);
  send.append(uiIcon("send"));
  send.type = "submit";
  const file = element("input");
  file.type = "file";
  file.accept = ".log,.jsonl,.txt";
  file.hidden = true;
  const attach = button("Attach log", () => file.click());
  attach.prepend(uiIcon("attach"));
  input.title = "Enter to send · Shift + Enter for a new line";
  const source = element("small");
  source.setAttribute("role", "status");
  const conversation = { history: [], root };
  const clear = button("Remove", () => { file.value = ""; syncFile(); });
  function syncFile() {
    clear.hidden = !file.files.length;
    source.textContent = file.files[0]?.name || "";
    conversation.pending?.finish("Log changed. Ask again.");
  }
  file.onchange = syncFile;
  syncFile();
  const actions = element("div", "", "assistant-actions");
  actions.append(attach, clear, send);
  input.onkeydown = event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  };
  const view = owner.context.view;
  const hint = element("div", "", "ask-starters");
  const heading = view === "Training" ? "Plan your run" : view === "Blueprints" ? "Build your model" : "Explore this tab";
  hint.append(uiIcon("spark"), element("h3", heading));
  for (const example of questionIdeas(view)) {
    const item = button(example, () => {
      if (!input.value.endsWith(example)) {
        input.value = input.value.trim() ? input.value.trimEnd() + "\n" + example : example;
      }
      input.focus();
    });
    item.append(uiIcon("arrow"));
    hint.append(item);
  }
  form.onsubmit = async event => {
    event.preventDefault();
    const question = input.value.trim();
    const target = assistantTarget();
    if (!question || send.disabled || !target || target.tab !== owner.tab || target.tool !== owner.tool || target.compute !== owner.compute) return;
    if (!model) {
      source.textContent = provider.endsWith(" ACP") ? "Load agent models first." : "Enter a model ID first.";
      return;
    }
    if (!agentProviders.has(provider) && !assistantKeys.has(provider)) {
      source.textContent = "Set a session key before sending.";
      return;
    }
    const previous = conversation.pending?.key || conversation.previous;
    conversation.pending?.finish("Superseded by a new question.");
    input.value = "";
    hint.hidden = true;
    send.disabled = attach.disabled = clear.disabled = true;
    const answer = element("article", "Investigating…");
    answer.setAttribute("aria-busy", "true");
    thread.append(element("p", question, "assistant-question"), answer);
    answer.scrollIntoView({ block: "nearest" });
    try {
      const attachment = file.files[0];
      const log = attachment ? await attachment.slice(-90000).text() : target.output || "";
      const reply = await invoke("ask_research", {
        request: {
          provider, model, question, previous, context: target.context,
          log: log.slice(-90000), history: conversation.history.slice(-3)
        }
      });
      if (reply.error) throw Error(reply.error);
      const text = reply.answer;
      answer.replaceChildren(
        element("small", reply.source + (reply.samples ? " · " + reply.samples + " samples · " + (attachment?.name || "tab run") : "")),
        element("p", text)
      );
      if (reply.evidence) {
        const details = element("details");
        details.append(element("summary", "Supporting evidence"), element("div", reply.evidence, "assistant-evidence"));
        answer.append(details);
      }
      conversation.history.push({ question, answer: [text, reply.evidence].filter(Boolean).join(" ") });
      conversation.previous = reply.proposal?.key;
      if (reply.proposal) reviewEdit(target, reply.proposal, answer, conversation);
    } catch (error) {
      answer.textContent = String(error);
      if (!input.value) input.value = question;
    } finally {
      answer.removeAttribute("aria-busy");
      send.disabled = attach.disabled = clear.disabled = false;
      if (root.isConnected && !root.closest("[hidden]")) answer.scrollIntoView({ block: "nearest" });
    }
  };
  form.append(input, file, source, actions);
  root.append(thread, hint, form);
  return root;
}

function assistantPanel() {
  const panel = element("section");
  panel.id = "research-chat";
  const picker = providerPicker();
  const body = element("div", "", "chat-body");
  const note = element("small", "Shares chat, tab settings and metric summary. Provider usage is billed separately from job limits.", "chat-note");
  panel.append(picker.box, body, note);
  let previousRoute;
  panel.refresh = () => {
    const target = assistantTarget();
    if (!target || !activeView) {
      body.replaceChildren(element("p", "Open a workspace tab to start a conversation.", "empty-result"));
      return;
    }
    if (!conversations.has(target.tab)) conversations.set(target.tab, new Map());
    const views = conversations.get(target.tab);
    const id = assistantModels.get(picker.provider.value) || "";
    const route = JSON.stringify([target.tool, target.compute, picker.provider.value, id]);
    if (route !== previousRoute) {
      previousRoute = route;
      picker.render();
    }
    const question = blockQuestions.get(target.tab);
    if (!id) {
      const prompt = element("div", "", "ask-setup-prompt ask-starters");
      const provider = picker.provider.value;
      const needsKey = !agentProviders.has(provider) && !assistantKeys.has(provider);
      const instructions = provider.endsWith(" ACP")
        ? `Choose Load models above to use your ${provider.replace(" ACP", "")} account. Open the provider menu to switch services.`
        : needsKey ? "Add a session API key in provider settings and enter a model ID above."
        : "Enter a model ID above and press Return to start chatting.";
      prompt.append(uiIcon("spark"), element("h3", question ? "Your question is ready" : "Connect your assistant"));
      if (question) prompt.append(element("p", question, "assistant-evidence"));
      prompt.append(element("p", instructions));
      if (!question) {
        const idea = questionIdeas(activeView)[0];
        const starter = button(idea, () => {
          blockQuestions.set(target.tab, idea);
          panel.refresh();
        });
        starter.append(uiIcon("arrow"));
        starter.title = "Prepare a question without sending it";
        prompt.append(starter);
      }
      // Keep the composer in view so Ask reads as a chat; it unlocks once a model is chosen.
      const waiting = element("form", "", "assistant-waiting");
      const draft = element("textarea");
      draft.disabled = true;
      draft.rows = 3;
      draft.value = question || "";
      draft.placeholder = provider.endsWith(" ACP") ? "Load models to start asking…" : "Choose a model to start asking…";
      draft.setAttribute("aria-label", "Ask the research assistant (unavailable until a model is chosen)");
      const send = element("button", "", "accent");
      send.type = "button";
      send.disabled = true;
      send.setAttribute("aria-label", "Send (unavailable until a model is chosen)");
      send.append(uiIcon("send"));
      const actions = element("div", "", "assistant-actions");
      actions.append(send);
      waiting.append(draft, actions);
      body.replaceChildren(prompt, waiting);
      return;
    }
    if (!views.has(route)) views.set(route, conversationView(target, picker.provider.value, id));
    const root = views.get(route);
    if (question) {
      const input = root.querySelector("textarea");
      if (!input.value.trim()) input.value = question;
      blockQuestions.delete(target.tab);
    }
    if (body.firstChild !== root) body.replaceChildren(root);
  };
  return panel;
}

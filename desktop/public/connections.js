// Provider clients own authentication. Desktop never asks for CLI secrets.
const computeSources = {
  "Hugging Face": "Bucket (owner/name)",
  "Modal": "Modal volume",
  "Lightning AI": "Data connection",
};
const researchAccounts = { ChatGPT: "Codex CLI", Claude: "Claude CLI", Gemini: "Gemini CLI" };
const connectionStates = new Map();

async function providerAction(provider, action, options = {}) {
  const result = await invoke("provider_action", {request:{provider, action, ...options}});
  if (result.error) throw new Error(result.error);
  return result;
}

function chooseCompute(state, provider) {
  state.compute ??= { provider: "", drafts: new Map() };
  const config = state.compute;
  if (config.provider === provider) return;
  config.drafts.set(config.provider, {
    fields: state.fields, image: config.image, volume: config.volume,
  });
  const draft = config.drafts.get(provider);
  config.image = draft?.image || "";
  config.volume = draft?.volume || "";
  state.fields = draft?.fields || (provider && activeTool === "posttrain" ? {output:"/work/adapter"} : {});
  config.provider = provider;
  showTool(activeTool);
}

// What each service is for, in a few words.
const providerUses = {
  "Hugging Face": "Download models and datasets, or train on its GPUs",
  "Modal": "Train on cloud GPUs", "Lightning AI": "Train on cloud GPUs",
  ChatGPT: "Research assistant, through Codex", Claude: "Research assistant", Gemini: "Research assistant",
};
// Each check runs once per visit and again on Refresh, or when you come back from signing in.
const signingIn = new Set();

// Accounts may be drawn again while a check runs, so the answer goes to whichever row is on screen.
function paintProvider(name) {
  document.querySelector(`#connections [data-provider="${CSS.escape(name)}"]`)?.paint();
}

function checkProvider(name) {
  connectionStates.set(name, { state: "checking", status: "Checking…" });
  paintProvider(name);
  providerAction(name, "check")
    .then(result => connectionStates.set(name, { state: result.state || "unknown", status: result.status }))
    .catch(error => connectionStates.set(name, { state: "unknown", status: String(error.message || error) }))
    .finally(() => paintProvider(name));
}

function connectionRow(name, providers) {
  const row = element("div", "", "connection-row");
  const paint = () => {
    const { state, status } = connectionStates.get(name) || { state: "checking", status: "Checking…" };
    row.dataset.state = state;
    const label = element("div", "", "connection-label");
    const line = element("small", "", "connection-status");
    line.setAttribute("role", "status");
    line.append(element("span", "", "status-dot"), status);
    label.append(element("strong", name), element("span", providerUses[name], "connection-use"), line);
    const actions = element("div", "", "connection-actions");
    if (state === "signed-out" || (state === "unknown" && name !== "Gemini")) {
      actions.append(button("Sign in", async () => {
        signingIn.add(name);
        try { await providerAction(name, "login"); }
        catch (error) { connectionStates.set(name, { state: "unknown", status: String(error.message || error) }); paint(); }
      }, "accent"));
    }
    if (state === "connected" || name === "Gemini") {
      if (providers === computeSources) {
        actions.append(button("Jobs", () => providerAction(name, "jobs").catch(() => {})),
          withIcon(button("Train", () => {
            openBrowserTab("Training");
            showTool("pretrain");
            chooseCompute(currentTaskState(), name);
          }), "external", true));
      } else {
        actions.append(withIcon(button("Use", () => {
          if (!researchIsOpen()) toggleResearch();
          document.querySelector("#research-view .research-nav button").click();
          const select = document.querySelector('#research-chat select[aria-label="Research provider"]');
          select.value = providers[name];
          select.dispatchEvent(new Event("change"));
          document.querySelector("#research-chat .assistant-bar input:not([hidden])")?.focus();
        }), "external", true));
      }
    }
    row.replaceChildren(label, actions);
  };
  row.dataset.provider = name;
  row.paint = paint;
  row.recheck = () => checkProvider(name);
  paint();
  return row;
}

function renderConnections(accounts) {
  const panel = $("connections");
  panel.hidden = !accounts;
  if (!accounts) return;
  const groups = [];
  for (const [heading, providers] of [["Models and training", computeSources], ["Research assistants", researchAccounts]]) {
    const group = element("section", "", "provider-group");
    group.append(element("h2", heading));
    for (const name of Object.keys(providers)) {
      group.append(connectionRow(name, providers));
    }
    groups.push(group);
  }
  panel.replaceChildren(...groups, element("p", "Signing in opens the service’s own command in Terminal, so Télos never sees your passwords. Each service bills you itself.", "provider-note"));
  for (const name of [...Object.keys(computeSources), ...Object.keys(researchAccounts)]) {
    if (!connectionStates.has(name)) checkProvider(name);
  }
}

// Coming back from Terminal after signing in checks those services again.
globalThis.addEventListener?.("focus", () => {
  if (!signingIn.size || $("connections").hidden) return;
  for (const name of signingIn) $("connections").querySelector(`[data-provider="${name}"]`)?.recheck();
  signingIn.clear();
});

function renderCompute(name,state) {
  const panel = $("compute");
  panel.replaceChildren();
  panel.hidden = !["pretrain","posttrain"].includes(name);
  $("task-form").classList.toggle("remote-training", Boolean(state.compute?.provider));
  if (panel.hidden) return;
  const select = element("select");
  select.setAttribute("aria-label","Training location");
  select.add(new Option("This computer",""));
  for (const key of Object.keys(computeSources)) select.add(new Option(key,key));
  const provider = state.compute?.provider || "";
  select.value = provider;
  select.onchange = () => chooseCompute(state,select.value);
  const line = element("div","","compute-line");
  line.append(element("strong","Train on"),select,withIcon(button("Accounts",()=>openBrowserTab("Accounts")),"external",true));
  panel.append(line);
  enhanceSelect(select,{compact:true});
  if (!provider) return;
  const options = state.compute;
  const fields = element("div","","compute-fields");
  for (const [key,label,example] of [
    ["image","CUDA image with Télos","registry.example/team/telos:cuda"],
    ["volume",computeSources[provider],provider === "Hugging Face" ? "team/training" : "training"],
  ]) {
    const wrap = element("label",label);
    const input = element("input");
    input.required = true;
    input.placeholder = example;
    input.value = options[key] || "";
    input.oninput = () => { options[key] = input.value.trim(); };
    wrap.append(input);
    fields.append(wrap);
  }
  const note = element("p", "T4 GPU · 30 min runtime limit. Use files already in /work on your remote storage. No local files are uploaded. Provider billing applies outside the local budget.");
  if (provider === "Lightning AI") note.append(" Lightning reports a service interruption. Check availability before submitting.");
  const message = element("p","","cloud-message");
  message.setAttribute("role","status");
  panel.append(fields,note,message);
  for (const row of $("task-fields").querySelectorAll(".path-field")) {
    row.querySelector("input").placeholder = "/work/" + ({config:"train.yaml",data:name === "pretrain" ? "tokens.bin" : "training.jsonl","checkpoint-dir":"checkpoints",checkpoint:"model",output:"adapter"}[row.dataset.fieldKey] || "");
  }
}

async function reviewCloud(tool, state, fields) {
  const {provider,image,volume} = state.compute;
  const message = $("compute").querySelector(".cloud-message");
  try {
    if (await invoke("research_budget",{action:"status"})) {
      throw new Error("A local spending limit is active. Remote jobs cannot enforce it. Use local training.");
    }
    if (!message.isConnected) return;
    const result = await providerAction(provider,"review",{tool,fields,image,volume});
    message.textContent = result.missing ? result.status : "Review the command in Terminal. Only typing RUN there submits a paid job. Monitor it from Accounts → Jobs.";
  } catch (e) {
    message.textContent = String(e);
  }
  message.scrollIntoView({block:"nearest"});
}

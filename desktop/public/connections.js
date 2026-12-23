// Provider clients own authentication. Desktop never asks for CLI secrets.
const computeSources = {
  "Modal": "Modal volume",
  "Lightning AI": "Data connection",
  "Hugging Face": "Bucket (owner/name)",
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

function renderConnections(accounts) {
  const panel = $("connections");
  panel.hidden = !accounts;
  if (!accounts) return;
  const groups = [];
  for (const [heading, providers] of [["Training compute",computeSources], ["Research assistants",researchAccounts]]) {
    const group = element("section", "", "provider-group");
    group.append(element("h2", heading));
    for (const name of Object.keys(providers)) {
      const row = element("div", "", "connection-row");
      const label = element("div");
      const status = element("small", connectionStates.get(name) || "Not checked");
      status.setAttribute("role","status");
      label.append(element("strong", name),status);
      const action = (title, key) => {
        const item = button(title, async () => {
          item.disabled = true;
          status.textContent = key === "check" ? "Checking…" : "Opening…";
          try {
            const result = await providerAction(name,key);
            status.textContent = result.status;
            if (key === "check") connectionStates.set(name, result.status);
          } catch (e) { status.textContent = String(e); }
          finally { item.disabled = false; }
        });
        item.title = key === "check" ? "Check CLI account status" : "Open " + name + " in Terminal";
        return item;
      };
      row.append(label,action("Check","check"),action("Sign in","login"));
      if (providers === computeSources) {
        row.append(action("Jobs","jobs"),withIcon(button("Train", () => {
          openBrowserTab("Training");
          showTool("pretrain");
          chooseCompute(currentTaskState(),name);
        }), "external", true));
      } else {
        row.append(withIcon(button("Use", () => {
          if (!researchIsOpen()) toggleResearch();
          document.querySelector("#research-view .research-nav button").click();
          const select = document.querySelector('#research-chat select[aria-label="Research provider"]');
          select.value = providers[name];
          select.dispatchEvent(new Event("change"));
          document.querySelector("#research-chat .assistant-bar input:not([hidden])")?.focus();
        }), "external", true));
      }
      group.append(row);
    }
    groups.push(group);
  }
  panel.replaceChildren(...groups,element("p","Sign in through the provider’s CLI in Terminal, then check the account here. Gemini verifies sign-in inside its CLI. ChatGPT uses Codex. Provider charges are separate.","provider-note"));
}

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

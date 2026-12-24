// Models from Hugging Face, the same wherever a model is chosen: search only what Télos can
// fine-tune on this computer, see whether it fits, and download it into the workspace.
// Downloads carry on in the background, beside any running task, and land in the Library.

const hubModelSearches = new Map();
const modelDownloads = new Map();
const downloadListeners = new Set();
// What to do with each model once it is down: the choice that started it.
const downloadWaiters = new Map();
let downloadPoll = null;

function searchHubModels(query) {
  const key = query.trim().toLowerCase();
  if (!hubModelSearches.has(key)) {
    const found = invoke("hub_models", { request: { query: key } });
    found.catch(() => hubModelSearches.delete(key));
    hubModelSearches.set(key, found);
  }
  return hubModelSearches.get(key);
}

// Licences as their makers write them; an unnamed one ("other") says nothing.
const LICENCES = { "apache-2.0": "Apache 2.0", mit: "MIT", "llama3.2": "Llama 3.2 licence", "llama3.1": "Llama 3.1 licence",
  llama3: "Llama 3 licence", gemma: "Gemma licence", "cc-by-4.0": "CC BY 4.0", "cc-by-nc-4.0": "CC BY-NC 4.0", openrail: "OpenRAIL" };
const licenceName = licence => !licence || licence === "other" ? "" : LICENCES[licence] || licence;

const downloadBusy = found => found && (found.state === "starting" || found.state === "downloading");

// A downloaded copy in the Library, by the repository it came from.
const downloadedModel = repo => libraryItems.find(item => item.kind === "checkpoint" && item.hub === repo && !item.adapter);

async function pollDownloads() {
  downloadPoll = null;
  const found = await invoke("model_download", { action: "status" }).catch(() => ({}));
  const finished = [];
  for (const [repo, state] of Object.entries(found)) {
    if (downloadBusy(modelDownloads.get(repo)) && state.state === "done") finished.push(repo);
    modelDownloads.set(repo, state);
  }
  if (finished.length) await loadLibrary(true).catch(() => {});
  for (const repo of finished) {
    const waiter = downloadWaiters.get(repo), local = downloadedModel(repo);
    downloadWaiters.delete(repo);
    if (waiter && local) waiter(local.path);
  }
  for (const listener of [...downloadListeners]) listener();
  if ([...modelDownloads.values()].some(downloadBusy)) downloadPoll = setTimeout(pollDownloads, 600);
}

function watchDownloads() {
  if (!downloadPoll) downloadPoll = setTimeout(pollDownloads, 300);
}

async function startModelDownload(repo) {
  modelDownloads.set(repo, { state: "starting" });
  for (const listener of [...downloadListeners]) listener();
  try {
    await invoke("model_download", { action: "start", repo });
  } catch (error) {
    modelDownloads.set(repo, { state: "failed", error: String(error) });
  }
  watchDownloads();
}

async function cancelModelDownload(repo) {
  downloadWaiters.delete(repo);
  await invoke("model_download", { action: "cancel", repo }).catch(() => {});
  modelDownloads.delete(repo);
  for (const listener of [...downloadListeners]) listener();
}

// Calls back while the node is on screen, and forgets it once it is gone.
function onDownloadChange(node, listener) {
  let shown = false;
  const wrapped = () => {
    if (node.isConnected) { shown = true; listener(); } else if (shown) downloadListeners.delete(wrapped);
  };
  downloadListeners.add(wrapped);
}

function parameterWords(count) {
  if (!count) return "";
  return count >= 1e9 ? `${(count / 1e9).toFixed(count >= 1e10 ? 0 : 1)} B parameters` : `${Math.round(count / 1e6)} M parameters`;
}

function downloadWords(found) {
  if (!found || found.state === "starting") return "Starting download…";
  if (found.state === "failed") return found.error || "The download stopped.";
  const share = found.total ? Math.min(1, found.done / found.total) : 0;
  return `Downloading · ${Math.round(share * 100)}% · ${formatBytes(found.done || 0)} of ${formatBytes(found.total || 0)}`;
}

function downloadBar(found) {
  const bar = element("span", "", "download-bar");
  const fill = element("span");
  fill.style.width = `${found?.total ? Math.min(100, (found.done / found.total) * 100) : 2}%`;
  bar.append(fill);
  return bar;
}

// One Hub model: who made it, how big it is, whether it fits, and the one thing to do with it.
function hubModelRow(model, use, started) {
  const row = element("div", "", "model-row");
  row.classList.toggle("refused", Boolean(model.refusal));
  const icon = element("span", "", "picker-icon");
  icon.append(uiIcon("cloud"));
  const text = element("span", "", "picker-text");
  const [owner, name] = model.id.split("/");
  const title = element("strong", "");
  title.append(element("span", owner + " / ", "model-owner"), name);
  const facts = [parameterWords(model.parameters), model.bytes ? "about " + formatBytes(model.bytes) : "", licenceName(model.license)];
  text.append(title, element("span", facts.filter(Boolean).join(" · "), "picker-meta"));
  const status = element("span", "", "model-fit");
  const action = element("span", "", "model-action");
  row.append(icon, text, action);
  text.append(status);
  function paint() {
    const found = modelDownloads.get(model.id), local = downloadedModel(model.id);
    status.className = "model-fit";
    if (model.refusal) {
      status.textContent = model.refusal;
      action.replaceChildren();
      return;
    }
    if (downloadBusy(found)) {
      status.replaceChildren(downloadBar(found), element("span", downloadWords(found)));
      status.classList.add("downloading");
      const cancel = button("Cancel", () => void cancelModelDownload(model.id));
      cancel.type = "button";
      action.replaceChildren(cancel);
      return;
    }
    if (found?.state === "failed") {
      status.textContent = downloadWords(found);
      status.classList.add("failed");
    } else {
      const gated = model.gated && !local && model.fits !== "no";
      status.textContent = gated ? "Accept its terms on Hugging Face first, then sign in under Accounts" : model.words;
      status.classList.add(gated ? "gated" : model.fits === "yes" ? "yes" : model.fits === "no" ? "no" : "maybe");
    }
    if (local) {
      const choose = button("Use", () => use(local.path, model), "primary-action");
      choose.type = "button";
      action.replaceChildren(choose);
      return;
    }
    const get = button("", () => {
      downloadWaiters.set(model.id, path => use(path, model));
      started?.(model);
      void startModelDownload(model.id);
    });
    get.type = "button";
    get.append(uiIcon("download"), element("span", found?.state === "failed" ? "Try again" : "Download"));
    get.setAttribute("aria-label", `Download ${model.id}${model.bytes ? ", about " + formatBytes(model.bytes) : ""}`);
    get.disabled = model.fits === "no";
    const page = model.gated && button("", () => invoke("open_hub_page", { url: model.url }).catch(() => {}), "model-page");
    if (page) {
      page.type = "button";
      page.append(uiIcon("external"));
      page.setAttribute("aria-label", "Open " + model.id + " on Hugging Face");
    }
    action.replaceChildren(...[page, get].filter(Boolean));
  }
  paint();
  onDownloadChange(row, paint);
  return row;
}

// Search box and results. use(path, model) runs once a model is in the workspace, at once
// for one already there or when its download finishes; started(model) when one begins.
function hubModelFinder(use, started) {
  const wrap = element("div", "", "model-finder");
  const box = element("input");
  box.type = "search";
  box.placeholder = "Search Hugging Face, like Qwen3, SmolLM or Llama";
  box.setAttribute("aria-label", "Search Hugging Face models");
  box.spellcheck = false;
  box.autocomplete = "off";
  const heading = element("p", "", "picker-heading");
  const list = element("div", "", "model-results");
  list.setAttribute("aria-live", "polite");
  const note = element("p", "Only models Télos can fine-tune on this computer can be downloaded.", "model-note");
  wrap.append(box, heading, list, note);
  let asked = 0, timer;
  async function show(query) {
    const ask = ++asked;
    heading.textContent = query ? "Searching…" : "Good first models";
    try {
      const found = await searchHubModels(query);
      if (ask !== asked) return;
      heading.textContent = query ? (found.models.length ? `Results for “${query}”` : "") : "Good first models";
      list.replaceChildren(...found.models.map(model => hubModelRow(model, use, started)));
      if (!found.models.length) list.append(element("p", `Nothing on Hugging Face matches “${query}”.`, "picker-empty"));
    } catch (error) {
      if (ask !== asked) return;
      heading.textContent = "";
      list.replaceChildren(element("p", String(error).replace(/^Error: /, "") || "Télos could not reach Hugging Face.", "picker-empty"));
    }
  }
  box.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => void show(box.value.trim()), 300); });
  box.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); clearTimeout(timer); void show(box.value.trim()); } });
  void loadLibrary().catch(() => {}).then(() => show(""));
  watchDownloads();
  return wrap;
}

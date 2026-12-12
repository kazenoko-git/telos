const TAB_STORAGE = "telos.workspace.tabs.v1";
const icons = {
  Generate: "M4 4l15 8-15 8 3-8z",
  Serve: "M4 5h16v5H4z M4 14h16v5H4z M7 7.5h1 M7 16.5h1",
  Datasets: "M4 7c0-4 16-4 16 0s-16 4-16 0z M4 7v10c0 4 16 4 16 0V7 M4 12c0 4 16 4 16 0",
  Training: "M3 19h18 M5 15l4-4 4 2 6-7",
  Evaluation: "M6 4h12v16H6z M9 9h6 M9 13h6 M9 16h4",
  Benchmarks: "M4 19h16 M7 15V9 M12 15V5 M17 15v-4",
  Verification: "M12 3l7 3v6c0 4-4 7-7 9-3-2-7-5-7-9V6z M9 12l2 2 4-4",
  Blueprints: "M3 4h6v5H3z M15 4h6v5h-6z M9 15h6v5H9z M6 9v3h12V9 M12 12v3",
  Accounts: "M15 8a3 3 0 1 1-6 0 3 3 0 0 1 6 0z M5 20v-2a7 7 0 0 1 14 0v2",
  Endpoints: "M4 6h6v6H4z M14 12h6v6h-6z M10 9h3l3 3",
};
const taskViews = Object.keys(icons);
const LAUNCHER = "New tab";
const blueprintTabs = new Map();
const tabId = () => Array.from(crypto.getRandomValues(new Uint32Array(4)), value => value.toString(16)).join("-");
let browserTabs = [];
let currentTab;
let draggedTab;

function tabIcon(view) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", "workspace-icon");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", icons[view] || "M12 5v14 M5 12h14");
  svg.append(path);
  return svg;
}

function persistTabs() {
  try { localStorage.setItem(TAB_STORAGE, JSON.stringify({ browserTabs, currentTab })); }
  catch { /* The current window still works if storage is unavailable. */ }
}

function renderBrowserTabs() {
  $("workspace-tabs").replaceChildren(...browserTabs.map(tab => {
    const wrapper = element("div", undefined, `browser-tab ${tab.id === currentTab ? "selected" : ""}`);
    wrapper.draggable = true;
    wrapper.dataset.id = tab.id;
    const select = button("", () => selectBrowserTab(tab.id), "browser-select");
    select.setAttribute("role", "tab");
    select.setAttribute("aria-selected", String(tab.id === currentTab));
    select.append(tabIcon(tab.view), element("span", tab.title || tab.view));
    const close = button("×", () => closeBrowserTab(tab.id), "browser-close");
    close.setAttribute("aria-label", `Close ${tab.title || tab.view}`);
    wrapper.append(select, close);
    wrapper.ondragstart = event => {
      draggedTab = tab.id;
      event.dataTransfer.setData("text/plain", tab.id);
      event.dataTransfer.effectAllowed = "move";
    };
    wrapper.ondragover = event => event.preventDefault();
    wrapper.ondrop = event => {
      event.preventDefault();
      const source = browserTabs.findIndex(item => item.id === draggedTab);
      const target = browserTabs.findIndex(item => item.id === tab.id);
      if (source < 0 || source === target) return;
      browserTabs.splice(target, 0, browserTabs.splice(source, 1)[0]);
      persistTabs();
      renderBrowserTabs();
    };
    return wrapper;
  }));
  $("rename-tab").disabled = !browserTabs.some(tab => tab.id === currentTab);
  $("workspace-tabs").querySelector(".selected")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function openBrowserTab(view, defaults) {
  const previous = view === LAUNCHER ? undefined
    : browserTabs.find(tab => tab.id === currentTab && tab.view === LAUNCHER);
  const tab = previous || { id: tabId(), view };
  tab.view = view;
  if (!previous) browserTabs.push(tab);
  if (defaults) forms.set(`${tab.id}:serve`, defaults);
  selectBrowserTab(tab.id);
}

function selectBrowserTab(id) {
  if (activeView === "Blueprints" && currentTab && graph) {
    blueprintTabs.set(currentTab, { graph, selected, report: lastReport, language,
      drafts: { ...drafts }, code: !$("code-view").hidden });
  }
  if (activeView === "Accounts") $("hosting-body").replaceChildren();
  currentTab = id;
  persistTabs();
  renderBrowserTabs();
  const view = browserTabs.find(tab => tab.id === id)?.view;
  $("launcher").hidden = Boolean(view && view !== LAUNCHER);
  if (view && view !== LAUNCHER) {
    showWorkspace(view);
    if (view === "Blueprints") {
      const saved = blueprintTabs.get(id);
      setGraph(saved?.graph || templates.residual);
      if (saved) {
        select(saved.selected);
        if (saved.report) renderReport(saved.report);
      }
      drafts.json = saved?.drafts.json || JSON.stringify(graph, null, 2);
      drafts.python = saved?.drafts.python || pythonStarter;
      showLanguage(saved?.language || "json");
      showCode(Boolean(saved?.code), false);
    }
  }
  else {
    hideWorkspace();
    $("launcher-tools").querySelector("button")?.focus();
  }
}

function closeBrowserTab(id) {
  const index = browserTabs.findIndex(tab => tab.id === id);
  if (index < 0) return;
  if (id === runningTab && runningTool) {
    selectBrowserTab(id);
    $("task-state").textContent = "Stop the current task before closing its tab.";
    return;
  }
  browserTabs.splice(index, 1);
  if (id === currentTab) selectBrowserTab(browserTabs[Math.min(index, browserTabs.length - 1)]?.id);
  else { persistTabs(); renderBrowserTabs(); }
  blueprintTabs.delete(id);
}

function installBrowserTabs() {
  let saved;
  try { saved = JSON.parse(localStorage.getItem(TAB_STORAGE)); } catch {}
  if (Array.isArray(saved?.browserTabs)) {
    browserTabs = saved.browserTabs.filter(tab => typeof tab.id === "string" && (taskViews.includes(tab.view) || tab.view === LAUNCHER));
  } else browserTabs = ["Generate", "Blueprints"].map(view => ({ id: tabId(), view }));
  $("launcher-tools").replaceChildren(...taskViews.map(view => {
    const choice = button("", () => openBrowserTab(view), "launcher-choice");
    choice.append(tabIcon(view), element("span", view));
    return choice;
  }));
  $("new-tab").onclick = () => openBrowserTab(LAUNCHER);
  $("rename-tab").onclick = () => {
    const tab = browserTabs.find(item => item.id === currentTab);
    if (!tab) return;
    $("tab-name-dialog").returnValue = "";
    $("tab-name").value = tab.title || tab.view;
    $("tab-name-dialog").showModal();
    $("tab-name").select();
  };
  $("tab-name-dialog").onclose = () => {
    if ($("tab-name-dialog").returnValue !== "apply") return;
    const tab = browserTabs.find(item => item.id === currentTab);
    if (!tab) return;
    tab.title = $("tab-name").value.trim() || undefined;
    persistTabs();
    renderBrowserTabs();
  };
  window.addEventListener("keydown", event => {
    if (!(event.metaKey || event.ctrlKey) || event.altKey) return;
    if (event.key.toLowerCase() === "t") { event.preventDefault(); openBrowserTab(LAUNCHER); }
    if (event.key.toLowerCase() === "w" && currentTab) { event.preventDefault(); closeBrowserTab(currentTab); }
  });
  selectBrowserTab(browserTabs.find(tab => tab.id === saved?.currentTab)?.id ?? browserTabs[0]?.id);
}

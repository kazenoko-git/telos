const TAB_STORAGE = "telos.workspace.tabs.v1";
const taskViews = ["Playground", "Serve", "Datasets", "Training", "Evaluation", "Benchmarks", "Verification",
  "Blueprints", "Accounts", "Endpoints", "Runs", "Library"];
const LAUNCHER = "New tab";
const tabId = () => Array.from(crypto.getRandomValues(new Uint32Array(4)), value => value.toString(16)).join("-");
let browserTabs = [];
let currentTab;
let draggedTab;
let renameTarget;
let renameReturnFocus;
let lastClosedTab;

function tabPanel(view) {
  if (view === LAUNCHER) return "launcher";
  if (view === "Blueprints") return "blueprints-view";
  if (view === "Accounts" || view === "Endpoints") return "hosting-view";
  if (view === "Runs") return "runs-view";
  if (view === "Library") return "library-view";
  if (view === "Playground") return "playground-view";
  return "task-view";
}

function tabIcon(view) {
  return viewIcon(view === LAUNCHER ? "New" : view);
}

// What a tab holds comes back after a restart: a Blueprints tab's model and run settings, and
// what each form was filled with. Undo history, results and scroll positions do not.
function savedBlueprint(tab) {
  const live = tab.id === currentTab && activeView === "Blueprints" && typeof graph !== "undefined" && graph;
  const from = live ? { graph, templateKey, blocksMode, runSettings: captureRunSettings() } : tab.blueprint;
  if (!from?.graph) return undefined;
  return { graph: from.graph, templateKey: from.templateKey, blocksMode: from.blocksMode, runSettings: from.runSettings };
}

function savedFields(tab) {
  if (!tab.tasks?.size) return undefined;
  const forms = {};
  for (const [name, state] of tab.tasks) if (Object.keys(state.fields || {}).length) forms[name] = state.fields;
  return Object.keys(forms).length ? forms : undefined;
}

// Edits save shortly after they stop, since quitting may not give the page a last moment.
let persistTimer;
function persistSoon() {
  clearTimeout(persistTimer);
  persistTimer = setTimeout(persistTabs, 400);
}

function persistTabs() {
  const layout = browserTabs.map(tab => ({ id: tab.id, view: tab.view, title: tab.title, tool: tab.tool,
    blueprint: tab.view === "Blueprints" ? savedBlueprint(tab) : undefined, forms: savedFields(tab) }));
  try { localStorage.setItem(TAB_STORAGE, JSON.stringify({ browserTabs: layout, currentTab })); }
  catch { /* The current window still works if storage is unavailable. */ }
}

function focusBrowserTab() {
  $("workspace-tabs").querySelector(".selected .browser-select")?.focus();
}

function moveBrowserTab(id, index, focus = false) {
  const source = browserTabs.findIndex(tab => tab.id === id);
  if (source < 0 || index < 0 || index >= browserTabs.length || source === index) return;
  browserTabs.splice(index, 0, browserTabs.splice(source, 1)[0]);
  persistTabs();
  renderBrowserTabs();
  if (focus) focusBrowserTab();
}

function refreshTabActivity(tab) {
  const select = $(`workspace-tab-${tab.id}`);
  if (!select) return;
  if (tab.runStatus) {
    select.parentElement.dataset.runState = tab.runStatus;
    select.setAttribute("aria-description", `Task status: ${tab.runStatus}`);
  } else {
    delete select.parentElement.dataset.runState;
    select.removeAttribute("aria-description");
  }
}

function handleTabKeys(event, tab) {
  const index = browserTabs.indexOf(tab);
  if (event.key === "Delete") {
    event.preventDefault();
    closeBrowserTab(tab.id, true);
    return;
  }
  if (event.key === "F2") {
    event.preventDefault();
    renameBrowserTab(tab);
    return;
  }
  const step = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
  if (step && event.altKey) {
    event.preventDefault();
    moveBrowserTab(tab.id, index + step, true);
    return;
  }
  const target = step ? (index + step + browserTabs.length) % browserTabs.length :
    event.key === "Home" ? 0 : event.key === "End" ? browserTabs.length - 1 : -1;
  if (target < 0) return;
  event.preventDefault();
  selectBrowserTab(browserTabs[target].id, true);
}

function renderBrowserTabs() {
  const labelCounts = new Map();
  for (const tab of browserTabs) {
    const base = tab.title || tab.view;
    labelCounts.set(base, (labelCounts.get(base) || 0) + 1);
  }
  const seenCounts = new Map();

  $("workspace-tabs").replaceChildren(...browserTabs.map(tab => {
    const selected = tab.id === currentTab;
    const base = tab.title || tab.view;
    const duplicate = (labelCounts.get(base) || 0) > 1;
    const seen = (seenCounts.get(base) || 0) + 1;
    seenCounts.set(base, seen);
    const label = duplicate ? `${base} (${seen})` : base;

    const wrapper = element("div", undefined, selected ? "browser-tab selected" : "browser-tab");
    wrapper.draggable = true;
    wrapper.dataset.id = tab.id;
    const select = button("", () => selectBrowserTab(tab.id, true), "browser-select");
    select.id = `workspace-tab-${tab.id}`;
    select.title = label;
    select.setAttribute("aria-label", label);
    select.tabIndex = selected ? 0 : -1;
    select.setAttribute("role", "tab");
    select.setAttribute("aria-selected", String(selected));
    if (selected) select.setAttribute("aria-controls", tabPanel(tab.view));
    select.append(tabIcon(tab.view), element("span", label));
    select.onkeydown = event => handleTabKeys(event, tab);
    select.ondblclick = () => renameBrowserTab(tab);
    const close = iconOnly(button("", () => closeBrowserTab(tab.id, true), "browser-close"), "x", `Close ${label}`);
    close.tabIndex = selected ? 0 : -1;
    wrapper.append(select, close);
    wrapper.ondragstart = event => {
      draggedTab = tab.id;
      event.dataTransfer.setData("text/plain", tab.id);
      event.dataTransfer.effectAllowed = "move";
    };
    wrapper.ondragend = () => { draggedTab = undefined; };
    wrapper.ondragover = event => {
      if (draggedTab) event.preventDefault();
    };
    wrapper.ondrop = event => {
      event.preventDefault();
      const source = browserTabs.findIndex(item => item.id === draggedTab);
      const target = browserTabs.findIndex(item => item.id === tab.id);
      if (source < 0 || source === target) return;
      const bounds = wrapper.getBoundingClientRect();
      const insertion = target + Number(event.clientX > bounds.left + bounds.width / 2);
      moveBrowserTab(draggedTab, insertion - Number(source < insertion));
      draggedTab = undefined;
    };
    return wrapper;
  }));
  browserTabs.forEach(refreshTabActivity);
  $("rename-tab").disabled = !browserTabs.some(tab => tab.id === currentTab);
  $("reopen-tab").hidden = !lastClosedTab;
  $("workspace-tabs").querySelector(".selected")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

const BUSY = new Set(["Starting", "Running", "Stopping"]);

// Links inside the app go to a tab that already shows that workspace, unless its job is still
// running; picking from a new tab fills that tab. Only + opens another tab.
function openBrowserTab(view, defaults) {
  const current = browserTabs.find(tab => tab.id === currentTab);
  const previous = view === LAUNCHER ? undefined
    : current?.view === LAUNCHER ? current
    : browserTabs.findLast(tab => tab.view === view && !BUSY.has(tab.runStatus));
  if (previous?.view === view && previous.view !== LAUNCHER) {
    if (defaults) Object.assign(taskState(previous, "serve").fields, defaults);
    selectBrowserTab(previous.id, true, true);
    return;
  }
  const tab = previous || { id: tabId(), view };
  if (previous) {
    delete tab.search;
    delete tab.scrollTop;
  }
  tab.view = view;
  if (!previous) browserTabs.push(tab);
  if (defaults) Object.assign(taskState(tab, "serve").fields, defaults);
  selectBrowserTab(tab.id, view !== LAUNCHER, true);
}

function selectBrowserTab(id, focus = false, refresh = false, previous) {
  if (id === currentTab && !refresh) {
    if (focus) focusBrowserTab();
    return;
  }
  closeOpenPicker(false);
  previous ??= browserTabs.find(tab => tab.id === currentTab);
  if (previous && previous.id !== id) {
    if (!activeView) previous.search = $("workspace-search").value;
    if (activeView !== "Blueprints") previous.scrollTop = $(tabPanel(activeView || LAUNCHER)).scrollTop;
  }
  if (activeView === "Blueprints" && previous) previous.blueprint = captureBlueprintWorkspace();
  if (activeView === "Accounts") $("hosting-body").replaceChildren();
  currentTab = id;
  persistTabs();
  renderBrowserTabs();
  const tab = browserTabs.find(item => item.id === id);
  const view = tab?.view ?? LAUNCHER;
  const panel = $(tabPanel(view));
  if (tab) {
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", `workspace-tab-${tab.id}`);
  } else {
    panel.removeAttribute("role");
    panel.removeAttribute("aria-labelledby");
  }
  $("launcher").hidden = view !== LAUNCHER;
  if (view === LAUNCHER) {
    hideWorkspace();
    const search = $("workspace-search");
    search.value = tab?.search || "";
    search.dispatchEvent(new Event("input"));
    if (!focus || !tab) search.focus();
  } else {
    showWorkspace(view);
    if (view === "Blueprints") restoreBlueprintWorkspace(tab.blueprint);
  }
  if (view !== "Blueprints") panel.scrollTop = tab?.scrollTop || 0;
  refreshResearch();
  if (focus && tab) focusBrowserTab();
}

function closeBrowserTab(id, focus = false) {
  const index = browserTabs.findIndex(tab => tab.id === id);
  if (index < 0) return;
  if (id === runningTask?.tab.id) {
    selectBrowserTab(id, focus);
    if (activeTool !== runningTask.name) showTool(runningTask.name);
    taskNotice(runningTask.state, "Stop the current task before closing its tab.");
    return;
  }
  const tab = browserTabs[index];
  lastClosedTab = { index, tab };
  browserTabs.splice(index, 1);
  if (id === currentTab) selectBrowserTab(browserTabs[Math.min(index, browserTabs.length - 1)]?.id, focus, false, tab);
  else {
    persistTabs();
    renderBrowserTabs();
    if (focus) focusBrowserTab();
  }
}

function reopenBrowserTab() {
  if (!lastClosedTab) return;
  const { index, tab } = lastClosedTab;
  lastClosedTab = undefined;
  browserTabs.splice(index, 0, tab);
  selectBrowserTab(tab.id, true);
}

function renameBrowserTab(tab) {
  if (!tab) return;
  renameTarget = tab.id;
  renameReturnFocus = document.activeElement;
  $("tab-name-dialog").returnValue = "";
  $("tab-name").value = tab.title || tab.view;
  $("reopen-tab-menu").hidden = !lastClosedTab;
  $("tab-name-dialog").showModal();
  $("tab-name").select();
}

function installTabScrolling() {
  const strip = $("workspace-tabs");
  function arrow(direction, label) {
    const control = button("", () => {
      // A page at a time, ending on a whole tab: revealing only the next partly hidden tab
      // could move the strip a few pixels per click.
      const page = strip.clientWidth * 0.8;
      const target = Math.max(0, Math.min(strip.scrollWidth - strip.clientWidth, strip.scrollLeft + direction * page));
      const starts = Array.from(strip.children).map(item => item.offsetLeft - strip.firstElementChild.offsetLeft);
      const end = strip.scrollWidth - strip.clientWidth;
      const edge = Math.max(0, ...starts.filter(x => x <= target));
      const snapped = target >= end - 1 || Math.abs(edge - strip.scrollLeft) < 8 ? target : edge;
      // Instant: this WebView drops smooth scrolling in the strip.
      strip.scrollLeft = snapped;
    }, "tab-menu");
    control.title = label;
    control.setAttribute("aria-label", label);
    control.setAttribute("aria-controls", strip.id);
    const icon = tabIcon(LAUNCHER);
    icon.firstChild.setAttribute("d", direction < 0 ? "M15 5l-7 7 7 7" : "M9 5l7 7-7 7");
    control.append(icon);
    control.hidden = true;
    return control;
  }
  const left = arrow(-1, "Show earlier tabs");
  const right = arrow(1, "Show later tabs");
  strip.before(left);
  strip.after(right);
  function updateEdges() {
    left.disabled = strip.scrollLeft <= 1;
    right.disabled = strip.scrollLeft + strip.clientWidth >= strip.scrollWidth - 1;
  }
  function fit() {
    // Measure without controls so they disappear as soon as all labels fit.
    left.hidden = right.hidden = true;
    if (strip.scrollWidth > strip.clientWidth + 1) left.hidden = right.hidden = false;
    strip.querySelector(".selected")?.scrollIntoView({ block: "nearest", inline: "nearest" });
    updateEdges();
  }
  new ResizeObserver(fit).observe(strip.parentElement);
  new MutationObserver(fit).observe(strip, {childList: true});
  strip.addEventListener("scroll", updateEdges, {passive: true});
  strip.addEventListener("wheel", event => {
    if (left.hidden || event.ctrlKey || event.shiftKey || Math.abs(event.deltaX) >= Math.abs(event.deltaY)) return;
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? strip.clientWidth : 1;
    strip.scrollLeft += unit * event.deltaY;
  }, {passive: false});
}

function installBrowserTabs() {
  installTabScrolling();
  let saved;
  try { saved = JSON.parse(localStorage.getItem(TAB_STORAGE)); } catch {}
  if (Array.isArray(saved?.browserTabs)) {
    const ids = new Set();
    for (const tab of saved.browserTabs) {
      // Generate became the Playground; tabs saved before keep their place.
      if (tab?.view === "Generate") tab.view = "Playground";
      if (typeof tab?.id !== "string" || !tab.id || ids.has(tab.id)) continue;
      if (!taskViews.includes(tab.view) && tab.view !== LAUNCHER) continue;
      const title = typeof tab.title === "string" ? tab.title.trim().slice(0, 32) : undefined;
      const restored = { id: tab.id, view: tab.view, title, tool: tab.tool };
      if (tab.blueprint?.graph && typeof tab.blueprint.graph === "object") {
        const saved = tab.blueprint;
        restored.blueprint = { graph: saved.graph, templateKey: saved.templateKey ?? "", blocksMode: saved.blocksMode ?? true,
          runSettings: saved.runSettings, selected: saved.graph.nodes?.[0]?.id, drafts: { json: JSON.stringify(saved.graph, null, 2) } };
      }
      if (tab.forms && typeof tab.forms === "object") {
        restored.tasks = new Map(Object.entries(tab.forms).filter(([, fields]) => fields && typeof fields === "object")
          .map(([name, fields]) => [name, { fields: { ...fields } }]));
      }
      browserTabs.push(restored);
      ids.add(tab.id);
    }
  } else browserTabs = ["Playground", "Blueprints"].map(view => ({ id: tabId(), view }));
  $("launcher-tools").replaceChildren(...taskViews.map(view => {
    const choice = button("", () => openBrowserTab(view), "launcher-choice");
    choice.append(tabIcon(view), element("span", view));
    return choice;
  }));
  installLauncher();
  $("new-tab").onclick = () => openBrowserTab(LAUNCHER);
  $("reopen-tab").onclick = reopenBrowserTab;
  const reopen = button("Reopen last closed tab", () => {
    $("tab-name-dialog").close();
    reopenBrowserTab();
  });
  reopen.id = "reopen-tab-menu";
  $("tab-name-dialog").querySelector("form").append(reopen);
  $("rename-tab").onclick = () => renameBrowserTab(browserTabs.find(item => item.id === currentTab));
  $("tab-name").onkeydown = event => {
    if (event.key !== "Enter" || event.isComposing) return;
    event.preventDefault();
    $("tab-name-dialog").close("apply");
  };
  $("tab-name-dialog").onclose = () => {
    const applied = $("tab-name-dialog").returnValue === "apply";
    if (applied) {
      const tab = browserTabs.find(item => item.id === renameTarget);
      if (tab) {
        const title = $("tab-name").value.trim();
        tab.title = title && title !== tab.view ? title : undefined;
        persistTabs();
        renderBrowserTabs();
      }
      focusBrowserTab();
    } else if (renameReturnFocus?.isConnected) {
      renameReturnFocus.focus();
    }
    renameReturnFocus = undefined;
  };
  window.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.isComposing || document.querySelector("dialog[open]")) return;
    if (event.ctrlKey && event.key === "Tab" && browserTabs.length > 1) {
      event.preventDefault();
      const index = browserTabs.findIndex(tab => tab.id === currentTab);
      const step = event.shiftKey ? -1 : 1;
      selectBrowserTab(browserTabs[(index + step + browserTabs.length) % browserTabs.length].id, true);
      return;
    }
    if (!(event.metaKey || event.ctrlKey) || event.altKey) return;
    if (!event.shiftKey && /^[1-9]$/.test(event.key)) {
      const target = event.key === "9" ? browserTabs.at(-1) : browserTabs[Number(event.key) - 1];
      if (target) {
        event.preventDefault();
        selectBrowserTab(target.id, true);
      }
      return;
    }
    if (event.key.toLowerCase() === "t") {
      event.preventDefault();
      if (event.shiftKey) reopenBrowserTab();
      else openBrowserTab(LAUNCHER);
    }
    if (event.key.toLowerCase() === "w" && currentTab) { event.preventDefault(); closeBrowserTab(currentTab, true); }
  });
  selectBrowserTab(browserTabs.find(tab => tab.id === saved?.currentTab)?.id ?? browserTabs[0]?.id, false, true);
}

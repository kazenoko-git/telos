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
  Runs: "M12 7v5l3 2 M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9z",
  Library: "M4 4h4v16H4z M10 4h4v16h-4z M16 5l4 1-3 14-4-1z",
};
const taskViews = Object.keys(icons);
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
  return "task-view";
}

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
  const layout = browserTabs.map(({ id, view, title, tool }) => ({ id, view, title, tool }));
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
    const close = button("×", () => closeBrowserTab(tab.id, true), "browser-close");
    close.tabIndex = selected ? 0 : -1;
    close.setAttribute("aria-label", `Close ${label}`);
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

function openBrowserTab(view, defaults) {
  const previous = view === LAUNCHER ? undefined
    : browserTabs.find(tab => tab.id === currentTab && tab.view === LAUNCHER);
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
      const edge = strip.getBoundingClientRect();
      const tabs = Array.from(strip.children);
      const next = direction < 0
        ? tabs.reverse().find(item => item.getBoundingClientRect().left < edge.left - 1)
        : tabs.find(item => item.getBoundingClientRect().right > edge.right + 1);
      if (next) next.scrollIntoView({ block: "nearest", inline: "nearest" });
      else strip.scrollLeft = direction < 0 ? 0 : strip.scrollWidth;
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
      if (typeof tab?.id !== "string" || !tab.id || ids.has(tab.id)) continue;
      if (!taskViews.includes(tab.view) && tab.view !== LAUNCHER) continue;
      const title = typeof tab.title === "string" ? tab.title.trim().slice(0, 32) : undefined;
      browserTabs.push({ id: tab.id, view: tab.view, title, tool: tab.tool });
      ids.add(tab.id);
    }
  } else browserTabs = ["Generate", "Blueprints"].map(view => ({ id: tabId(), view }));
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

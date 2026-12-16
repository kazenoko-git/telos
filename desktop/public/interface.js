const outlines = {
  folder: "M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z M3 10h18",
  file: "M5 3h9l5 5v13H5Z M14 3v6h5 M9 13h6 M9 17h4",
  attach: "M9 13l7-7a2.2 2.2 0 0 1 3 3L9 19a4 4 0 0 1-6-6L14 2 M7 15l9-9",
  send: "M12 20V4 M5 11l7-7 7 7",
  spark: "M10 3Q11 12 19 13Q11 14 10 22Q9 14 1 13Q9 12 10 3Z M19 2v6 M16 5h6",
  settings: "M3 7h5m4 0h9M3 17h10m4 0h4 M8 5h4v4H8z M13 15h4v4h-4z",
  play: "M6 4l13 8-13 8Z",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  plus: "M12 5v14M5 12h14",
  more: "M6 12h.01M12 12h.01M18 12h.01",
  sliders: "M4 6h16M4 12h16M4 18h16 M9 4v4M15 10v4M11 16v4",
  pin: "M15 4l5 5-3 3 1 5-4-4-5 5-1-1 5-5-4-4 5 1 3-3Z",
  chevron: "M6 9l6 6 6-6",
  check: "M5 12.5l4.5 4.5L19 7.5",
  refresh: "M20 12a8 8 0 1 1-2.34-5.66L20 8.5M20 4v4.5h-4.5",
  key: "M7 14a4 4 0 1 1 3.7-2.5L21 11.5v3h-3v2.5h-3v-2.5h-4.3A4 4 0 0 1 7 14Z",
  inspector: "M3 5h18v14H3z M15 5v14",
  layers: "M12 3l9 5-9 5-9-5 9-5Z M3 13l9 5 9-5",
  x: "M6 6l12 12M18 6L6 18",
};

function uiIcon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "workspace-icon");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", outlines[name] || outlines.arrow);
  svg.append(path);
  return svg;
}

// Paper/Dark-themed accessible listbox picker replacing native macOS <select> popups.
let openPicker = null;
let pickerCounter = 0;

function closeOpenPicker(restoreFocus = false) {
  if (!openPicker) return;
  const active = openPicker;
  openPicker = null;
  active.close(restoreFocus);
}

window.addEventListener("pointerdown", event => {
  if (!openPicker) return;
  if (openPicker.trigger.contains(event.target) || openPicker.menu.contains(event.target)) return;
  closeOpenPicker(false);
}, true);

window.addEventListener("resize", () => {
  if (openPicker) openPicker.position();
});

window.addEventListener("scroll", event => {
  if (!openPicker) return;
  if (openPicker.menu.contains(event.target)) return;
  openPicker.position();
}, true);

function enhanceSelect(select, { emptyText = "No options available", compact = false } = {}) {
  if (!select || select._picker) {
    select?._picker?.sync();
    return select?._picker;
  }
  const id = `picker-menu-${++pickerCounter}`;
  select.classList.add("native-select-hidden");
  select.tabIndex = -1;
  select.setAttribute("aria-hidden", "true");

  const wrap = document.createElement("div");
  wrap.className = compact ? "picker-wrap picker-compact" : "picker-wrap";
  select.parentNode?.insertBefore(wrap, select);
  wrap.append(select);

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "picker-trigger";
  trigger.setAttribute("role", "combobox");
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  trigger.setAttribute("aria-controls", id);
  const labelSpan = document.createElement("span");
  labelSpan.className = "picker-value";
  const chevron = uiIcon("chevron");
  chevron.classList.add("picker-chevron");
  trigger.append(labelSpan, chevron);
  wrap.append(trigger);

  const menu = document.createElement("div");
  menu.id = id;
  menu.className = "picker-menu";
  menu.setAttribute("role", "listbox");
  menu.hidden = true;

  let activeIndex = -1;
  let typeahead = "";
  let typeaheadTimer = null;

  function syncLabels() {
    const ariaLabel = select.getAttribute("aria-label");
    if (ariaLabel) {
      trigger.setAttribute("aria-label", ariaLabel);
      menu.setAttribute("aria-label", ariaLabel);
    }
    const labelFor = select.id ? document.querySelector(`label[for="${CSS.escape(select.id)}"]`) : null;
    if (labelFor && !ariaLabel) {
      const lid = labelFor.id || `${id}-label`;
      labelFor.id = lid;
      trigger.setAttribute("aria-labelledby", `${lid} ${id}-val`);
      labelSpan.id = `${id}-val`;
    }
  }

  function optionEntries() {
    return [...select.options].map((opt, index) => ({
      index,
      value: opt.value,
      label: opt.textContent || opt.value,
      disabled: opt.disabled,
      selected: opt.value === select.value,
    }));
  }

  function sync() {
    syncLabels();
    wrap.hidden = select.hidden;
    trigger.disabled = select.disabled;
    const loading = select.dataset.loading === "true";
    const selectedOpt = select.options[select.selectedIndex] || [...select.options].find(o => o.value === select.value);
    const text = loading ? "Loading models…" : (selectedOpt ? selectedOpt.textContent : emptyText);
    labelSpan.textContent = text;
    trigger.title = text;
    trigger.classList.toggle("is-placeholder", !selectedOpt || selectedOpt.value === "");
    if (!menu.hidden) renderMenu();
  }

  function highlight(idx) {
    const items = [...menu.querySelectorAll('[role="option"]:not([aria-disabled="true"])')];
    if (!items.length) {
      activeIndex = -1;
      trigger.removeAttribute("aria-activedescendant");
      return;
    }
    const clamped = Math.max(0, Math.min(idx, items.length - 1));
    activeIndex = clamped;
    items.forEach((item, i) => {
      item.classList.toggle("is-active", i === clamped);
    });
    const current = items[clamped];
    trigger.setAttribute("aria-activedescendant", current.id);
    current.scrollIntoView({ block: "nearest" });
  }

  function chooseValue(value) {
    const changed = select.value !== value;
    select.value = value;
    sync();
    closeOpenPicker(true);
    if (changed) {
      select.dispatchEvent(new Event("input", { bubbles: true }));
      select.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }

  function renderMenu() {
    menu.replaceChildren();
    activeIndex = -1;
    trigger.removeAttribute("aria-activedescendant");
    const loading = select.dataset.loading === "true";
    const errorMsg = select.dataset.error || "";
    const entries = optionEntries();
    if (loading) {
      const note = document.createElement("div");
      note.className = "picker-empty";
      note.textContent = "Loading…";
      menu.append(note);
      return;
    }
    if (errorMsg) {
      const note = document.createElement("div");
      note.className = "picker-empty is-error";
      note.textContent = errorMsg;
      menu.append(note);
      return;
    }
    if (!entries.length) {
      const note = document.createElement("div");
      note.className = "picker-empty";
      note.textContent = emptyText;
      menu.append(note);
      return;
    }
    let enabledPos = 0;
    let selectedPos = 0;
    for (const entry of entries) {
      const item = document.createElement("div");
      item.id = `${id}-opt-${entry.index}`;
      item.className = "picker-option";
      item.setAttribute("role", "option");
      item.setAttribute("aria-selected", String(entry.selected));
      if (entry.disabled) {
        item.setAttribute("aria-disabled", "true");
        item.classList.add("is-disabled");
      } else {
        const myPos = enabledPos++;
        if (entry.selected) selectedPos = myPos;
        item.addEventListener("pointerenter", () => highlight(myPos));
        // Commit on release so scrolling, a cancelled press, and accessibility
        // clicks follow the same selection path.
        item.addEventListener("mousedown", event => event.preventDefault());
        item.addEventListener("click", () => chooseValue(entry.value));
      }
      const check = uiIcon("check");
      check.classList.add("picker-check");
      const text = document.createElement("span");
      text.textContent = entry.label;
      text.title = entry.label;
      item.append(check, text);
      menu.append(item);
    }
    highlight(selectedPos);
  }

  function mountHost() {
    return trigger.closest("dialog") || document.body;
  }

  function position() {
    if (menu.hidden) return;
    const rect = trigger.getBoundingClientRect();
    const host = mountHost();
    const isDialog = host.tagName === "DIALOG";
    const viewportW = window.innerWidth;
    const viewportH = window.innerHeight;
    const gap = 4;
    const minW = Math.max(rect.width, 160);
    const maxW = Math.min(Math.max(rect.width + 64, 240), viewportW - 16);
    menu.style.minWidth = `${minW}px`;
    menu.style.maxWidth = `${maxW}px`;

    const spaceBelow = viewportH - rect.bottom - gap - 8;
    const spaceAbove = rect.top - gap - 8;
    const openUp = spaceBelow < 160 && spaceAbove > spaceBelow;
    const maxHeight = Math.max(110, Math.min(280, openUp ? spaceAbove : spaceBelow));
    menu.style.maxHeight = `${maxHeight}px`;

    if (isDialog) {
      const hostRect = host.getBoundingClientRect();
      const left = Math.max(8, Math.min(rect.left - hostRect.left, hostRect.width - minW - 8));
      menu.style.position = "absolute";
      menu.style.left = `${left}px`;
      if (openUp) {
        menu.style.top = "auto";
        menu.style.bottom = `${hostRect.bottom - rect.top + gap}px`;
      } else {
        menu.style.bottom = "auto";
        menu.style.top = `${rect.bottom - hostRect.top + gap}px`;
      }
    } else {
      const menuW = Math.min(maxW, Math.max(minW, menu.scrollWidth || minW));
      const left = Math.max(8, Math.min(rect.left, viewportW - menuW - 8));
      menu.style.position = "fixed";
      menu.style.left = `${left}px`;
      if (openUp) {
        menu.style.top = "auto";
        menu.style.bottom = `${viewportH - rect.top + gap}px`;
      } else {
        menu.style.bottom = "auto";
        menu.style.top = `${rect.bottom + gap}px`;
      }
    }
  }

  function open() {
    if (trigger.disabled) return;
    if (openPicker && openPicker.trigger !== trigger) closeOpenPicker(false);
    trigger.focus({ preventScroll: true });
    const host = mountHost();
    if (menu.parentNode !== host) host.append(menu);
    menu.hidden = false;
    trigger.setAttribute("aria-expanded", "true");
    renderMenu();
    position();
    openPicker = api;
  }

  function close(restoreFocus = false) {
    clearTimeout(typeaheadTimer);
    typeahead = "";
    menu.hidden = true;
    menu.remove();
    trigger.setAttribute("aria-expanded", "false");
    trigger.removeAttribute("aria-activedescendant");
    if (restoreFocus) trigger.focus({ preventScroll: true });
  }

  trigger.addEventListener("click", () => {
    if (menu.hidden) open();
    else closeOpenPicker(false);
  });

  trigger.addEventListener("keydown", event => {
    const items = [...menu.querySelectorAll('[role="option"]:not([aria-disabled="true"])')];
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (menu.hidden) open();
      else highlight(activeIndex + 1);
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      if (menu.hidden) open();
      else highlight(activeIndex - 1);
      return;
    }
    if (event.key === "Home" && !menu.hidden) {
      event.preventDefault();
      highlight(0);
      return;
    }
    if (event.key === "End" && !menu.hidden) {
      event.preventDefault();
      highlight(items.length - 1);
      return;
    }
    if ((event.key === "Enter" || event.key === " ") && !menu.hidden) {
      event.preventDefault();
      const target = items[activeIndex];
      if (target) {
        const optIdx = Number(target.id.split("-opt-").at(-1));
        const opt = select.options[optIdx];
        if (opt && !opt.disabled) chooseValue(opt.value);
      }
      return;
    }
    if (event.key === "Escape" && !menu.hidden) {
      event.preventDefault();
      event.stopPropagation();
      closeOpenPicker(true);
      return;
    }
    if (event.key === "Tab" && !menu.hidden) {
      closeOpenPicker(false);
      return;
    }
    if (event.isComposing || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === " " && menu.hidden) return; // Native button activation opens the list.
    if (event.key.length !== 1 && !(event.key === "Backspace" && typeahead)) return;
    event.preventDefault();
    if (menu.hidden) open();
    const choices = [...menu.querySelectorAll('[role="option"]:not([aria-disabled="true"])')];
    if (!choices.length) return;
    clearTimeout(typeaheadTimer);
    menu.querySelector(".picker-search-note")?.remove();
    typeahead = event.key === "Backspace" ? typeahead.slice(0, -1) : typeahead + event.key.toLowerCase();
    const labels = choices.map(item => item.querySelector("span").textContent.toLowerCase());
    let match = labels.findIndex(label => label.startsWith(typeahead));
    if (match < 0) match = labels.findIndex(label => label.includes(typeahead));
    if (match >= 0) {
      highlight(match);
    } else {
      activeIndex = -1;
      trigger.removeAttribute("aria-activedescendant");
      choices.forEach(item => item.classList.remove("is-active"));
      const note = document.createElement("div");
      note.className = "picker-empty picker-search-note";
      note.setAttribute("role", "status");
      note.textContent = `No match for “${typeahead}”. Press Backspace or try again.`;
      menu.prepend(note);
      menu.scrollTop = 0;
    }
    typeaheadTimer = setTimeout(() => {
      typeahead = "";
      menu.querySelector(".picker-search-note")?.remove();
    }, 1200);
  });

  // Sync when programmatic changes update options or value
  select.addEventListener("change", sync);
  const observer = new MutationObserver(sync);
  observer.observe(select, { childList: true, subtree: true, attributes: true, attributeFilter: ["hidden", "disabled", "data-loading", "data-error"] });

  const api = { trigger, menu, wrap, open, close, sync, position };
  select._picker = api;
  sync();
  return api;
}

function refreshSelect(select) {
  if (!select) return;
  if (select._picker) select._picker.sync();
  else enhanceSelect(select);
}

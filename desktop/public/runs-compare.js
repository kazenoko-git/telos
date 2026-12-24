// Runs side by side: pick two to four runs in the list to overlay their charts and see
// which settings and results differ.
const compareRunIds = new Set();
const COMPARE_LIMIT = 4;

function comparePick(record) {
  const picked = compareRunIds.has(record.id);
  const pick = button("", () => {
    if (compareRunIds.has(record.id)) compareRunIds.delete(record.id);
    else if (compareRunIds.size < COMPARE_LIMIT) {
      // The run on screen joins when it is the same kind, so one click compares the two.
      const shown = savedRuns.find(run => run.id === selectedRunId);
      if (!compareRunIds.size && shown && shown.id !== record.id && shown.kind === record.kind) compareRunIds.add(shown.id);
      compareRunIds.add(record.id);
      if (compareRunIds.size === 1) selectedRunId = record.id;
    }
    renderRuns();
  }, "run-pick");
  pick.setAttribute("aria-pressed", String(picked));
  pick.setAttribute("aria-label", (picked ? "Stop comparing " : "Compare ") + record.title);
  pick.title = picked ? "Remove from the comparison" : compareRunIds.size >= COMPARE_LIMIT ? `Up to ${COMPARE_LIMIT} runs` : "Compare";
  pick.disabled = !picked && compareRunIds.size >= COMPARE_LIMIT;
  if (picked) pick.classList.add("series-" + [...compareRunIds].indexOf(record.id));
  pick.append(uiIcon(picked ? "check" : "plus"));
  return pick;
}

// One line per run, on shared axes; steps may differ between runs.
function overlayChart(series, key, label) {
  const lines = series.map(item => ({ ...item, points: item.rows.filter(row => Number.isFinite(row[key])) }))
    .filter(item => item.points.length);
  if (!lines.length) return null;
  const ns = "http://www.w3.org/2000/svg";
  const width = 560, height = 200, left = 52, right = 12, top = 12, bottom = 28;
  const all = lines.flatMap(item => item.points);
  const x0 = Math.min(...all.map(row => row.step)), x1 = Math.max(...all.map(row => row.step));
  let y0 = Math.min(...all.map(row => row[key])), y1 = Math.max(...all.map(row => row[key]));
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  const x = step => left + (width - left - right) * (x1 === x0 ? .5 : (step - x0) / (x1 - x0));
  const y = value => top + (height - top - bottom) * (1 - (value - y0) / (y1 - y0));
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "run-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", label + ": " + lines.map(item => `${item.name} ends at ${item.points.at(-1)[key]}`).join("; "));
  const add = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
    return node;
  };
  const decimals = Math.min(4, Math.max(0, 2 - Math.floor(Math.log10(y1 - y0))));
  const format = value => value.toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  for (const value of [y0, (y0 + y1) / 2, y1]) {
    add("line", { x1: left, x2: width - right, y1: y(value), y2: y(value), class: "grid" });
    add("text", { x: left - 6, y: y(value) + 4, "text-anchor": "end" }, format(value));
  }
  add("text", { x: left, y: height - 8, "text-anchor": "start" }, "step " + x0.toLocaleString());
  add("text", { x: width - right, y: height - 8, "text-anchor": "end" }, "step " + x1.toLocaleString());
  for (const item of lines) {
    const line = add("polyline", { points: item.points.map(row => `${x(row.step)},${y(row[key])}`).join(" "), class: "line series-" + item.index });
    line.append(Object.assign(document.createElementNS(ns, "title"), { textContent: item.name }));
  }
  const figure = element("figure", "", "run-figure");
  const caption = element("figcaption");
  caption.append(element("strong", label));
  const legend = element("span", "", "compare-legend");
  for (const item of lines) {
    const entry = element("span", "", "legend-entry series-" + item.index);
    entry.append(element("i"), `${item.name} · ${format(item.points.at(-1)[key])}`);
    legend.append(entry);
  }
  caption.append(legend);
  figure.append(caption, svg);
  return figure;
}

// Rows of label → one value per run; rows that differ come first, the rest fold away.
function compareTable(heading, records, rowsOf) {
  const labels = [];
  const values = records.map(record => new Map(rowsOf(record) || []));
  for (const map of values) for (const label of map.keys()) if (!labels.includes(label)) labels.push(label);
  if (!labels.length) return null;
  const differs = label => new Set(values.map(map => map.get(label) ?? "—")).size > 1;
  const table = rows => {
    const grid = element("div", "", "compare-grid");
    grid.style.setProperty("--runs", records.length);
    grid.append(element("span", "", "compare-corner"));
    records.forEach((record, i) => grid.append(element("strong", record.title, "compare-head series-" + i)));
    for (const label of rows) {
      grid.append(element("span", label, "compare-label"));
      values.forEach(map => grid.append(element("span", map.get(label) ?? "—", "compare-value")));
    }
    return grid;
  };
  const changed = labels.filter(differs), same = labels.filter(label => !differs(label));
  const section = element("section", "", "run-section");
  section.append(element("h3", heading));
  if (changed.length) section.append(table(changed));
  else section.append(element("p", "The same in every run.", "compare-same"));
  if (same.length && changed.length) {
    const fold = element("details", "", "compare-fold");
    fold.append(element("summary", `The same in every run (${same.length})`), table(same));
    section.append(fold);
  }
  return section;
}

// One run picked: its page, with a line saying what the pick is for.
function comparisonHint() {
  const hint = element("div", "", "compare-hint");
  hint.append(element("span", "Pick another run in the list to compare it with this one."),
    button("Cancel", () => { compareRunIds.clear(); renderRuns(); }));
  $("run-page").prepend(hint);
}

function renderRunComparison(records) {
  const header = element("header", "", "run-header");
  const title = element("div");
  const kinds = new Set(records.map(record => RUN_KINDS[record.kind] || record.kind));
  title.append(element("h2", `Comparing ${records.length} runs`),
    element("p", [...kinds].join(" · ")));
  header.append(title, button("Done comparing", () => { compareRunIds.clear(); renderRuns(); }));
  const parts = [header];
  const series = records.map((record, index) => ({ name: record.title + " · " + runWhen(record), index, rows: liveMetrics(record) || [] }));
  const charts = [overlayChart(series, "loss", "Loss"), overlayChart(series, "tokens_per_second", "Tokens per second")].filter(Boolean);
  if (charts.length) parts.push(...charts);
  else parts.push(element("p", "None of these runs recorded a chart.", "compare-same"));
  parts.push(...[compareTable("Results", records, record => record.summary),
    compareTable("Settings", records, readableDetails)].filter(Boolean));
  $("run-page").replaceChildren(...parts);
}

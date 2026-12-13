// Keep imported research data in the owning tab, outside persisted workspace metadata.
function readTrial(text) {
  let rows;
  try {
    const data = JSON.parse(text);
    rows = Array.isArray(data) ? data : data?.results ?? [data];
  } catch {
    rows = text.trim().split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line));
  }
  if (!Array.isArray(rows) || !rows.length || rows.some(row => !row || typeof row !== "object"))
    throw Error("Choose a JSON record, array of records or JSONL training log.");
  const series = key => rows.map(row => row[key]).filter(Number.isFinite);
  const speeds = series("tokens_per_second").filter(n => n > 0).sort((a,b) => a-b);
  const mid = Math.floor(speeds.length / 2);
  const speed = speeds.length ? (speeds[mid] + speeds[Math.floor((speeds.length-1)/2)]) / 2 : null;
  const losses = series("loss");
  const loss = losses.at(-1);
  const zero = series("zero_advantage_fraction").at(-1);
  const score = series("accuracy").at(-1);
  if ([speed, loss, zero, score].every(n => n == null)) throw Error("No supported metrics found.");
  const notes = [];
  if (zero >= .5) notes.push(`${(100*zero).toFixed(1)}% zero advantages. Check reward variation across each rollout group.`);
  if (losses.length >= 3 && loss > losses.at(-2) && losses.at(-2) > losses.at(-3))
    notes.push("Loss rose twice in succession. Inspect batch composition and learning rate before changing settings.");
  const conditions = {};
  for (const key of ["model","tokenizer","batch_size","grad_accum","seq_len","hardware"]) {
    const values = new Set(rows.map(row => row[key]));
    if (values.size === 1 && rows[0][key] != null) conditions[key] = JSON.stringify(rows[0][key]);
  }
  return { speed, loss, score, zero, notes, conditions, count: rows.length };
}

function showResearch(tab) {
  if (tab.research) return $("research-view").replaceChildren(tab.research);
  const root = tab.research = element("div");
  $("research-view").replaceChildren(root);
  root.append(element("h1", "Research assistant"), element("p",
    "Compare local JSON or JSONL snapshots. Files stay in this tab. Reload a log to check newer steps."));
  const grid = element("section", "", "trials");
  const report = element("section");
  report.setAttribute("aria-live", "polite");
  const trials = [];
  const budget = element("section", "", "research-budget");
  budget.append(element("h2", "Plan an A → B → B → A comparison"));
  const fields = ["Tokens per trial", "USD per hour", "Total budget (USD)"].map(name => {
    const label = element("label", name);
    const input = element("input");
    input.type = "number";
    input.min = 0;
    input.step = "any";
    input.oninput = update;
    label.append(input);
    budget.append(label);
    return input;
  });
  const estimate = element("p");
  budget.append(estimate);
  function update() {
    const [a,b] = trials;
    report.replaceChildren();
    estimate.textContent = "Load two throughput samples and enter positive values to estimate four runs. No jobs will start.";
    if (!a || !b) return;
    const unknown = ["model","tokenizer","batch_size","grad_accum","seq_len","hardware"]
      .filter(key => !a.conditions[key] || a.conditions[key] !== b.conditions[key]);
    report.append(element("p", unknown.length ? "Different, variable or missing settings — " + unknown.join(", ") :
      "Recorded settings match. Check warmup, power mode and evaluation data separately."));
    if (a.score != null && b.score != null)
      report.append(element("p", "Accuracy change (B − A)  " + (b.score-a.score).toFixed(4)));
    if (!a.speed || !b.speed) return;
    report.append(element("p", "Observed throughput B / A  " + (b.speed/a.speed).toFixed(3) + "×. This ratio alone does not establish a win."));
    const [tokens,rate,cap] = fields.map(input => input.valueAsNumber);
    if (![tokens,rate,cap].every(n => n > 0)) return;
    const hours = 2*tokens*(1/a.speed+1/b.speed)/3600;
    const cost = hours*rate;
    estimate.textContent = `Estimated ${(60*hours).toFixed(1)} min · $${cost.toFixed(3)} · ${cost > cap ? "Over budget" : "Within budget"} before startup, retries and billing minimums. Budget is advisory.`;
  }
  for (const [i,title] of ["A · Baseline","B · Candidate"].entries()) {
    const card = element("article");
    const file = element("input");
    file.type = "file";
    file.accept = ".json,.jsonl";
    file.setAttribute("aria-label", title);
    const output = element("div", "Supported fields include tokens_per_second, loss, accuracy and zero_advantage_fraction.");
    file.onchange = async () => {
      const selected = file.files[0];
      trials[i] = null;
      update();
      file.disabled = true;
      try {
        if (!selected || selected.size > 8*1024*1024) throw Error("Choose a file up to 8 MiB.");
        const trial = trials[i] = readTrial(await selected.text());
        output.replaceChildren(element("p", selected.name + " · " + trial.count + " records"));
        for (const [label,value] of [["Median tok/s",trial.speed],["Latest loss",trial.loss],
          ["Latest accuracy",trial.score],["Zero advantage fraction",trial.zero]]) {
          if (value != null) output.append(element("p", label + "   " + Number(value.toPrecision(6))));
        }
        for (const note of trial.notes) output.append(element("strong", note));
      } catch (error) { output.textContent = error.message; }
      finally { file.disabled = false; file.value = ""; update(); }
    };
    card.append(element("h2", title),file,output);
    grid.append(card);
  }
  root.append(grid, report, budget);
  update();
}

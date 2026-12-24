window.addEventListener("error", event => {
  const description = document.getElementById("task-description");
  if (description && !document.querySelector(".browser-tab")) description.textContent = event.message;
});

const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
const rootStyle = document.documentElement;

if (navigator.platform.startsWith("Mac")) rootStyle.classList.add("macos");

function applyAppearance() {
  const theme = document.getElementById("theme").value;
  rootStyle.dataset.theme = theme === "system" ? (systemDark.matches ? "dark" : "light") : theme;
  rootStyle.dataset.accent = document.getElementById("accent").value;
  rootStyle.dataset.density = document.getElementById("density").value;
  if (document.getElementById("graph-view")?.offsetWidth && typeof renderGraph === "function" && typeof graph !== "undefined" && graph) renderGraph();
}

for (const setting of document.querySelectorAll("#preferences select")) {
  const key = "telos.appearance." + setting.id;
  try {
    const saved = localStorage.getItem(key);
    if ([...setting.options].some(option => option.value === saved)) setting.value = saved;
  } catch { /* Appearance can still change during this session. */ }
  setting.onchange = () => {
    applyAppearance();
    try { localStorage.setItem(key, setting.value); } catch {}
  };
  if (typeof enhanceSelect === "function") enhanceSelect(setting, { compact: true });
}
systemDark.addEventListener("change", applyAppearance);

const prefsDialog = document.getElementById("preferences");
const appearanceBtn = document.getElementById("appearance");
appearanceBtn.onclick = () => {
  prefsDialog.showModal();
  for (const setting of prefsDialog.querySelectorAll("select")) refreshSelect(setting);
};
prefsDialog.addEventListener("close", () => {
  closeOpenPicker?.(false);
  appearanceBtn.focus();
});
applyAppearance();

function installLauncher() {
  const descriptions = {
    Playground: "Talk to your models side by side",
    Serve: "Start a model server",
    Datasets: "Prepare training data",
    Training: "Train a Blueprint or language model",
    Evaluation: "Score a checkpoint",
    Benchmarks: "Measure model performance",
    Verification: "Run installation checks",
    Blueprints: "Design a neural network",
    Accounts: "Sign in and manage API keys",
    Endpoints: "Manage and prompt hosted models",
    Runs: "Review past training and evaluation runs",
    Library: "Checkpoints, data and results you made",
  };
  const search = $("workspace-search");
  const shortcuts = [
    ["Build my first model", "Blueprints", "colors", "learn beginner blocks rgb no code"],
    ["Use a dataset", "Datasets", "dataprep", "import local corpus hugging face huggingface"],
    ["Fine-tune a model", "Training", "posttrain", "lora qlora sft dpo grpo jsonl"],
    ["Train a Blueprint", "Training", "project", "blocks projects audio video images graphs"],
    ["Pretrain a language model", "Training", "pretrain", "yaml pretraining"],
  ];
  const quick = shortcuts.map(([label, view, key, keywords]) => {
    const item = button(label, () => {
      if (key === "colors") startColorLesson();
      else {
        openBrowserTab(view);
        if (activeTool !== key) showTool(key);
      }
      search.value = "";
      filter();
    });
    item.dataset.search = [label, keywords, key].join(" ").toLowerCase();
    return item;
  });
  $("quick-start").replaceChildren(...quick);
  const choices = [...$("launcher-tools").children];
  for (const choice of choices) {
    const name = choice.textContent.trim();
    choice.append(element("small", descriptions[name]));
    choice.dataset.search = [name, descriptions[name], ...Object.values(desktopTools)
      .filter(tool => tool.view === name).map(tool => tool.label)].join(" ").toLowerCase();
  }
  function filter() {
    const query = search.value.trim().toLowerCase();
    const words = query.replaceAll("-", " ").split(/\s+/);
    for (const item of [...quick, ...choices]) {
      const haystack = item.dataset.search.replaceAll("-", " ");
      item.hidden = !words.every(word => haystack.includes(word));
    }
    $("quick-start").hidden = quick.every(item => item.hidden);
    $("no-workspaces").hidden = [...quick, ...choices].some(item => !item.hidden);
  }
  const results = () => {
    const items = search.value.trim() ? [...quick, ...choices] : [...choices, ...quick];
    return items.filter(item => !item.hidden);
  };
  search.oninput = filter;
  search.onfocus = () => search.select();
  search.onkeydown = event => {
    if (event.isComposing) return;
    const first = results()[0];
    if (event.key === "Escape" && search.value) {
      event.preventDefault();
      search.value = "";
      filter();
    }
    if (event.key === "Enter") first?.click();
    if (event.key === "ArrowDown") {
      event.preventDefault();
      first?.focus();
    }
  };
  $("launcher").addEventListener("keydown", event => {
    if (event.isComposing || event.defaultPrevented || event.altKey || event.metaKey || event.ctrlKey) return;
    const items = results();
    const index = items.indexOf(event.target);
    if (index < 0) return;
    if (event.key === "Escape" || event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      const next = event.key === "Escape" ? search : items[index + (event.key === "ArrowUp" ? -1 : 1)];
      (next || search).focus();
    }
  });
}

function renderSignedOut(context) {
  const endpoints = context.view === "Endpoints";
  const intro = element("section", undefined, "connection-intro");
  const title = element("h1", endpoints ? "Connect to " : "Your Télos ");
  title.append(element("em", endpoints ? "your models." : "account."));
  intro.append(title, element("p", endpoints
    ? "Reserve an endpoint, try a prompt, and share a model running on your computer."
    : "Manage your API keys and hosted models from the same account you use in the CLI."));
  const form = accountSignIn(context);
  form.querySelector("h2")?.remove();
  form.setAttribute("aria-label", "Sign in to Télos");
  intro.append(form);
  const local = element("aside", undefined, "local-note");
  const diagram = document.createElement("canvas");
  diagram.width = 720;
  diagram.height = 290;
  diagram.setAttribute("aria-hidden", "true");
  drawConnection(diagram);
  local.append(diagram, element("h2", "Working locally?"),
    element("p", "Serve a checkpoint on this computer without signing in. Connect any OpenAI-compatible client to the local URL."),
    withIcon(button("Open Serve", () => openBrowserTab("Serve")), "external", true));
  $("hosting-body").replaceChildren(intro, local);
}

// A small notebook sketch of a model sending its output to a client.
function drawConnection(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.scale(2, 2);
  ctx.strokeStyle = ctx.fillStyle = "#453d55";
  ctx.lineWidth = 1.4;
  ctx.lineJoin = ctx.lineCap = "round";
  const layers = [[28, [55, 93]], [78, [30, 73, 116]], [128, [54, 92]]];
  for (const [index, [x, ys]] of layers.entries()) {
    for (const y of ys) {
      if (index) for (const prev of layers[index - 1][1]) {
        ctx.beginPath();
        ctx.moveTo(x - 43, prev);
        ctx.lineTo(x - 7, y);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, Math.PI * 2);
      ctx.fillStyle = index === 1 ? "#dac9f1" : "#fffdf8";
      ctx.fill();
      ctx.stroke();
    }
  }
  ctx.stroke(new Path2D("M137 54 Q150 55 158 72 Q150 92 137 92 M158 72 C181 72 186 49 217 62 M211 53 L219 63 207 67"));
  ctx.save();
  ctx.translate(285, 73);
  ctx.rotate(0.055);
  ctx.fillStyle = "#fffdf8";
  ctx.beginPath();
  ctx.roundRect(-50, -38, 100, 76, 6);
  ctx.fill();
  ctx.stroke();
  ctx.stroke(new Path2D("M-50 -22 H50 M-35 -4 L-27 3 -35 10 M-20 11 H-7 M-32 24 H22"));
  for (const x of [-40, -33, -26]) {
    ctx.beginPath();
    ctx.arc(x, -30, 1.5, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.restore();
}

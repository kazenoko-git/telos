const blueprintRunDialog = $("blueprint-run-dialog");
const blueprintRunStatus = $("blueprint-run-status");
const trainedCheckpoints = new Map();
let activeBlueprintRun;
let blueprintBusy = false;
let generatedPath = "";
blueprintRunDialog.addEventListener("cancel", event => {
  if (blueprintBusy) event.preventDefault();
});
$("blueprint-image-copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(generatedPath);
    blueprintRunStatus.textContent = "PNG path copied.";
  } catch {
    blueprintRunStatus.textContent = generatedPath;
  }
};

function clearBlueprintImage() {
  $("blueprint-image-empty").hidden = false;
  $("blueprint-image").querySelector("canvas").hidden = true;
  $("blueprint-image").querySelector("figcaption").hidden = true;
}

$("blueprint-run-open").addEventListener("click", () => {
  const blueprint = visibleSource();
  const graphSource = !blueprint.python && JSON.parse(blueprint.source);
  const nodes = graphSource ? graphSource.nodes.filter(node => node.op === "custom") : [];
  activeBlueprintRun = blueprint;
  $("blueprint-checkpoint").value = trainedCheckpoints.get(blueprint.source) ?? "";
  $("blueprint-sampler-label").hidden = blueprint.python;
  $("blueprint-sampler").hidden = blueprint.python;
  $("blueprint-trust-label").hidden = !blueprint.python && !nodes.length;
  $("blueprint-trust").checked = false;
  $("blueprint-run-options").open = false;
  $("blueprint-training-result").hidden = true;
  $("blueprint-sampler").value = nodes.length === 1 ? nodes[0].id : "";
  clearBlueprintImage();
  blueprintRunStatus.textContent = "";
  blueprintRunDialog.showModal();
});

for (const [id, folder] of [["blueprint-dataset", true], ["blueprint-checkpoint", false]]) {
  $(id + "-browse").addEventListener("click", async () => {
    try {
      const path = await invoke("pick_tool_path", { folder });
      if (path) $(id).value = path;
    } catch (error) {
      blueprintRunStatus.textContent = String(error);
    }
  });
}

async function runBlueprintImage(action) {
  if (blueprintBusy) return;
  blueprintBusy = true;
  const buttons = [$("blueprint-train"), $("blueprint-sample"), $("blueprint-run-close")];
  for (const button of buttons) button.disabled = true;
  clearBlueprintImage();
  try {
    const { source, python } = activeBlueprintRun;
    if (action === "train" && !$("blueprint-updates").reportValidity()) return;
    if (action === "sample" && !$("blueprint-checkpoint").value.trim()) {
      blueprintRunStatus.textContent = "Train a model or choose its checkpoint first.";
      $("blueprint-run-options").open = true;
      $("blueprint-checkpoint").focus();
      return;
    }
    if ((python || JSON.parse(source).nodes.some(node => node.op === "custom")) && !$("blueprint-trust").checked) {
      blueprintRunStatus.textContent = "Allow this Blueprint to run local Python first.";
      $("blueprint-trust").focus();
      return;
    }
    blueprintRunStatus.textContent = action === "train" ? "Training from random weights…" : "Generating image from noise…";
    const result = await invoke("run_blueprint", { request: {
      source, action,
      dataset: $("blueprint-dataset").value.trim(),
      steps: $("blueprint-updates").valueAsNumber,
      checkpoint: $("blueprint-checkpoint").value.trim(),
      sampler_node: $("blueprint-sampler").value.trim(),
    } });
    if (action === "train") {
      trainedCheckpoints.set(source, result.checkpoint);
      $("blueprint-checkpoint").value = result.checkpoint;
      const summary = $("blueprint-training-result");
      summary.hidden = false;
      summary.textContent = `${result.steps} updates · ${result.images} images · Loss ${result.initial_loss.toFixed(4)} → ${result.final_loss.toFixed(4)}`;
      blueprintRunStatus.textContent = "Checkpoint saved. Ready to generate.";
      return;
    }
    const figure = $("blueprint-image");
    const canvas = figure.querySelector("canvas");
    canvas.width = result.width;
    canvas.height = result.height;
    const context = canvas.getContext("2d");
    const image = context.createImageData(result.width, result.height);
    for (let i = 0; i < result.width * result.height; i++) {
      image.data.set(result.rgb.slice(3 * i, 3 * i + 3), 4 * i);
      image.data[4 * i + 3] = 255;
    }
    context.putImageData(image, 0, 0);
    generatedPath = result.image;
    $("blueprint-image-empty").hidden = true;
    $("blueprint-image-size").textContent = `${result.width} × ${result.height} · PNG`;
    canvas.hidden = false;
    figure.querySelector("figcaption").hidden = false;
    blueprintRunStatus.textContent = "Generated image saved as PNG.";
  } catch (error) {
    blueprintRunStatus.textContent = String(error);
  } finally {
    blueprintBusy = false;
    for (const button of buttons) button.disabled = false;
  }
}

$("blueprint-train").onclick = () => runBlueprintImage("train");
$("blueprint-sample").onclick = () => runBlueprintImage("sample");

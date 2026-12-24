// Descriptions double as search terms. Keep the actual operator name everywhere.
const blockHelp = {
  linear: "Mix incoming numbers into new features or scores. Each output learns its own weights.",
  relu: "Keep positive values and turn negative ones into zero. This lets stacked layers learn more complex patterns.",
  gelu: "Smoothly weaken negative values and keep most large positive values.",
  sigmoid: "Turn each score into a number between zero and one.",
  softmax: "Turn scores into probabilities that add up to one along a dimension.",
  tanh: "Squeeze values into the range from −1 to 1.",
  conv1d: "Find short patterns in sound, like an audio waveform, or in a time series.",
  conv2d: "Find patterns like edges in small patches of an image.",
  conv3d: "Look for patterns across video frames or slices of a volume.",
  embedding: "Turn text tokens, like words, into lists of numbers the model can learn.",
  attention: "Let each position gather useful information from other positions.",
  dropout: "Randomly switch off some values during training to reduce memorization.",
  add: "Combine two paths by adding their values.",
  concat: "Join two lists of features along one dimension.",
  reshape: "Rearrange the same numbers into a different shape.",
  flatten: "Turn several dimensions into one long list.",
  max_pool2d: "Shrink an image by keeping the strongest value in each patch.",
  mean: "Average values along a dimension.",
  mse_loss: "Measure prediction errors by averaging their squares. Larger mistakes count more.",
  cross_entropy: "Measure how poorly the scores predict the correct category.",
  branch: "Run one path if the condition is true and the other if it is false.",
  cond: "Choose between two results for each example or value.",
  loop: "Repeat a group of blocks a fixed number of times.",
  until: "Repeat until a condition is met or the step limit is reached.",
  scan: "Remember a state as you visit each step in a sequence.",
  lstm: "Remember information across a sequence and learn what to forget.",
  gru: "Update a memory at each step in a sequence.",
  pool3d: "Shrink video or 3D data by keeping the strongest value in each small region.",
  up3d: "Learn to enlarge a video or 3D volume by spreading each value across nearby positions.",
  amax: "Keep the largest value along a chosen dimension.",
  conv_transpose2d: "Learn how to enlarge an image by painting a small patch for each input value.",
  positional_embedding: "Give each position a learned pattern so the model can tell the order of words or frames.",
  avg_pool2d: "Shrink an image by averaging nearby pixels.",
  upsample: "Resize an image by filling in pixels from nearby values.",
  identity: "Pass the input through unchanged. Useful as a placeholder while building a path.",
  layer_norm: "Center and scale each example’s features to help keep training stable.",
  rms_norm: "Scale features by their typical size while preserving their relative values.",
  group_norm: "Divide channels into groups and normalize each group separately for each example.",
  batch_norm2d: "Learn a consistent scale for each image channel using statistics from a batch of images.",
  silu: "Let each value control how much of itself passes through, smoothly fading large negative values.",
  broadcast_spatial: "Repeat the same features across an image so every pixel gets that information.",
  unsqueeze: "Add a dimension of size one, such as a single channel for a grayscale image.",
  squeeze: "Remove a dimension of size one while keeping every value.",
  permute: "Change the order of dimensions, for example to put image channels before height and width.",
  slice: "Keep a range of positions, like the first few frames of a video.",
  index_select: "Pick rows or positions using one shared list of indices.",
  gather: "Pick values by position using a separate index for each output location.",
  scatter_add: "Send values to numbered destinations and add those that land in the same place.",
  chunk: "Split a list of features into smaller pieces for separate paths.",
  sub: "Subtract the second input from the first to find their difference.",
  mul: "Multiply matching values. Use zeros and ones on one path to mask parts of another.",
  div: "Divide matching values. Keep the second input away from zero.",
  scale_shift: "Multiply each value by a scale and then add an offset.",
  clamp: "Keep numbers within a range by replacing extremes with the nearest limit.",
  sum: "Add up values along a chosen dimension.",
  matmul: "Multiply matrices by pairing rows with columns and summing their products.",
  sinusoidal_embedding: "Turn a position or time step into a pattern of waves at different frequencies.",
  randn_like: "Make random noise with the same shape as the input.",
  constant: "Provide a fixed value that stays the same during training.",
  cross_attention: "Let one sequence look up information in another, like image regions looking at words.",
  rnn: "Read a sequence one step at a time, carrying a memory of earlier steps.",
  ssm_step: "Update a state space model’s memory with one new observation from a time series.",
  graph_aggregate: "Collect information from connected neighbors to update each node in a graph.",
  moe_dispatch: "Route each input to a few specialist networks and combine their answers.",
  cosine_schedule: "Plan how much noise to add at each step of diffusion using a smooth curve.",
  ddpm_add_noise: "Mix clean examples with noise so a diffusion model can practice removing it.",
  ddpm_reverse_step: "Use the model’s prediction to take one denoising step toward a cleaner sample.",
  reparameterize: "Sample a variation around a learned average while allowing the model to learn from the result.",
  l1_loss: "Measure how far predictions miss their targets by averaging absolute differences.",
  bce_with_logits: "Score yes or no predictions using raw scores. Useful when several labels can be true.",
  kl_divergence: "Encourage a VAE to use codes distributed like standard random noise so you can sample new examples.",
  clip_contrastive_loss: "Teach matching pairs, like images and captions, to score higher than unrelated pairs.",
  compare: "Test a number against a threshold to make a true or false decision for an If block.",
  subgraph: "Group blocks into a reusable function. Open the group to edit the steps inside.",
  custom: "Load a Python module from your computer. Only approve code you trust.",
  function: "Run your own Python locally. Only approve code you trust.",
};

const blockQuestions = new WeakMap();

function askAboutBlocks() {
  const target = assistantTarget();
  if (!target) return;
  const block = activeGraph().nodes.find(n => n.id === selected);
  const goal = graph.training?.adapter === "colors" ? "I want to predict the strongest color channel. " : "";
  const question = block
    ? "Explain what " + (catalog[block.op]?.label || block.op) + " does in this model, with a simple example. What should I try next?"
    : "I’m new to machine learning. Help me choose my next block and explain why.";
  blockQuestions.set(target.tab, goal + question);
  if (!researchIsOpen()) toggleResearch();
  document.querySelector("#research-view .research-nav button").click();
  document.querySelector("#research-view .conversation textarea")?.focus();
}

const colorLesson = () => ({
  version: 1, name: "Color detective", nodes: [], outputs: {},
  inputs: {color: {shape: [2, 3], dtype: "float32"}},
  training: {adapter: "colors", steps: 200, batch_size: 32, lr: 0.02},
  inference: {output: "prediction", mode: "probabilities"},
});

function startColorLesson() {
  // A new Blueprints tab opens on the lesson itself, so the default Blueprint's weights, updates and
  // data never show first. An open Blueprints tab that is reused switches to it.
  pendingBlueprint = colorLesson();
  openBrowserTab("Blueprints");
  if (pendingBlueprint) {
    pendingBlueprint = null;
    blocksMode = true;
    showCode(false);
    setGraph(colorLesson());
  }
  $("graph-view").scrollTop = 0;
}

function colorStep(g) {
  const nodes = g.nodes;
  if (!nodes.length) return {
    title: "Find patterns in color", op: "linear", width: 12,
    text: "Each color starts as three numbers for red, green and blue. A Linear block mixes them into 12 new numbers the model can learn from.",
  };
  const last = nodes.at(-1);
  if (nodes.length === 1 && last.op === "linear" && last.params?.out_features !== 3) return {
    title: "Keep positive signals", op: "relu", text: blockHelp.relu,
  };
  if (last.op !== "linear" || last.params?.out_features !== 3) return {
    title: "Give each color a score", op: "linear", width: 3,
    text: "Add a final Linear block with three outputs. The highest score will be the model’s guess.",
  };
  return null;
}

function renderGuide(stack, g) {
  if (g !== graph) return;
  const lesson = g.training?.adapter === "colors";
  if (!lesson && g.nodes.length) return;
  const panel = element("section", "", "block-guide");
  panel.setAttribute("aria-label", lesson ? "Color detective guide" : "Getting started");
  let title = "What would you like to build?";
  let text = "Learn by predicting which color is strongest. To start your own idea, search for a task like “shrink an image” and drag a block here.";
  let action = button("Build a color classifier", startColorLesson, "accent");
  if (!lesson && Object.keys(starterModels).length) {
    panel.classList.add("is-starters");
    panel.append(element("h2", "Start from something that works"),
      element("p", "Each of these trains in about a second and shows what it learned. Then change any block and train again."),
      starterCards());
    const more = element("p", "", "guide-more");
    more.append(button("Build a color classifier step by step", startColorLesson), button("Ask Research", askAboutBlocks, "guide-ask"));
    panel.append(more);
    stack.append(panel);
    return;
  }
  if (lesson) {
    const step = colorStep(g);
    if (step) {
      title = step.title;
      text = step.text;
      action = button("Add " + catalog[step.op].label, () => {
        const last = g.nodes.at(-1);
        const prev = [...g.nodes].reverse().find(n => n.op === "linear");
        const params = step.width ? {in_features: prev?.params?.out_features || 3, out_features: step.width} : {};
        createNode(step.op, {from: last?.id || "color", params});
      }, "accent");
    } else {
      const trained = trainedCheckpoints.has(JSON.stringify(g, null, 2));
      title = trained ? "Try a color" : "Teach your model";
      text = trained ? "Choose a color and press Run. Compare the guess with the actual red, green and blue values. What happens near a tie?" :
        "Press Train to practice on 768 colors. The loss curve shows how much the model gets wrong. Lower is better.";
      action = null;
    }
  }
  panel.append(element("h2",title), element("p",text));
  if (action) panel.append(action);
  panel.append(button("Ask Research", askAboutBlocks, "guide-ask"));
  stack.append(panel);
}

let starterModels = {};

function starterCards() {
  const cards = element("div", "", "starter-cards");
  for (const [key, model] of Object.entries(starterModels)) {
    const card = button("", () => openStarter(key), "starter-card");
    card.append(uiIcon(ICONS["starter-" + key] ? "starter-" + key : "spark", "workspace-icon starter-icon"),
      element("strong", model.name), element("span", model.description));
    cards.append(card);
  }
  return cards;
}

// Load a starter and train it at once, so the first thing a beginner sees is a model that works.
function openStarter(key) {
  blocksMode = true;
  showCode(false);
  setGraph(structuredClone(starterModels[key]), "starter-" + key);
  $("graph-view").scrollTop = 0;
  queueMicrotask(() => runBlueprintAction("train"));
}

// Descriptions double as search terms. Keep the actual operator name everywhere.
const blockHelp = {
  linear: "Mix incoming numbers into new features or scores. Each output learns its own weights.",
  relu: "Keep positive values and turn negative ones into zero. This lets stacked layers learn more complex patterns.",
  gelu: "Smoothly weaken negative values and keep most large positive values.",
  sigmoid: "Turn each score into a number between zero and one.",
  softmax: "Turn scores into probabilities that add up to one along a dimension.",
  tanh: "Squeeze values into the range from −1 to 1.",
  conv1d: "Find short patterns in audio or a time series.",
  conv2d: "Find patterns like edges in small patches of an image.",
  conv3d: "Look for patterns across video frames or slices of a volume.",
  embedding: "Give each token (like a word) a list of numbers the model can learn.",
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

function startColorLesson() {
  blocksMode = true;
  showCode(false);
  setGraph({
    version: 1, name: "Color detective", nodes: [], outputs: {},
    inputs: {color: {shape: [2, 3], dtype: "float32"}},
    training: {adapter: "colors", steps: 200, batch_size: 32, lr: 0.02},
    inference: {output: "prediction", mode: "probabilities"},
  });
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
  let title = "What would you like to build?";
  let text = "Try predicting whether red, green or blue is strongest in a color. Or pick any block from the library to build your own model.";
  let action = button("Build a color classifier", startColorLesson, "accent");
  if (lesson) {
    const step = colorStep(g);
    if (step) {
      title = step.title;
      text = step.text;
      action = button("Add " + catalog[step.op].label, () => {
        const last = g.nodes.at(-1);
        const prev = [...g.nodes].reverse().find(n => n.op === "linear");
        const params = step.width ? {in_features: prev?.params.out_features || 3, out_features: step.width} : {};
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

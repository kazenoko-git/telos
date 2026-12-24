// What a model is and what to expect from it, in one line, from what the Library read in its config.
// A small or barely trained model is good to learn with, but its replies are rough: say so before it answers.
const TOY_STEPS = 2000;

const sameModel = (item, path) => path && (item.path === path || item.path.endsWith("/" + path.replace(/^\/+/, "")));

// "test": random weights, made for testing code. "toy": trained here, briefly. "real": anything else known.
function modelGrade(item, items = []) {
  if (!item) return "unknown";
  if (item.testModel) return "test";
  if (item.tuned) {
    const base = items.find(other => sameModel(other, item.tuned.basePath));
    return base ? modelGrade(base, items) : item.hub ? "real" : "unknown";
  }
  if (item.hub) return "real";
  if (item.practice) return "toy";
  if (item.steps !== undefined) return item.steps < TOY_STEPS ? "toy" : "real";
  return "unknown";
}

const plural = (count, word) => `${Number(count).toLocaleString()} ${word}${count === 1 ? "" : "s"}`;

function modelAbout(item, items = []) {
  if (!item) return { grade: "unknown", text: "" };
  const grade = modelGrade(item, items);
  const parts = [];
  if (item.tuned) {
    parts.push(`Fine-tuned here from ${item.tuned.base}` + (item.tuned.steps ? ` for ${plural(item.tuned.steps, "step")}` : ""));
  } else if (item.hub) parts.push(grade === "test" ? "From Hugging Face" : "From Hugging Face · " + item.hub);
  else if (item.practice) parts.push("A practice run on random tokens");
  else if (item.steps !== undefined) parts.push(`Trained here for ${plural(item.steps, "step")}` + (item.trainedOn ? ` on ${item.trainedOn}` : ""));
  if (grade === "test") parts.push((item.tuned ? "its base is " : "") + "a test model with random weights: expect noise");
  else if (grade === "toy") parts.push(item.practice ? "it has learned nothing to say"
    : (item.tuned ? "its base is " : "") + "a toy: expect text-shaped nonsense");
  return { grade, text: parts.join(" · ") };
}

// Which model to open the Playground with: the best trained, never a test model when another exists.
// Ties go to the first, which the Library lists newest first.
function modelRank(item, items = []) {
  const grade = modelGrade(item, items);
  if (grade === "test") return 0;
  // A fine-tune ranks just above the model it came from.
  const base = item.tuned && items.find(other => sameModel(other, item.tuned.basePath));
  if (base) return modelRank(base, items) + 0.01;
  if (grade === "toy") return 1 + Math.min(item.steps || 0, TOY_STEPS) / TOY_STEPS;
  return grade === "real" ? 3 : 2;
}

function bestModel(items, usable) {
  let best = null, rank = -1;
  for (const item of items.filter(usable)) {
    const score = modelRank(item, items);
    if (score > rank) { best = item; rank = score; }
  }
  return best;
}

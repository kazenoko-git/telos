const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

// runs.js's estimate and duration helpers, with the rest of the app stubbed.
function load(runs) {
  const scope = { invoke: async () => [], element: () => ({}), button: () => ({}), uiIcon: () => ({}),
    $: () => ({ addEventListener() {}, append() {}, replaceChildren() {} }), document: { querySelector: () => null, addEventListener() {} }, liveRuns: new Set(), setInterval() {}, setTimeout() {}, window: { addEventListener() {} } };
  vm.createContext(scope);
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../desktop/public/runs.js"), "utf8"), scope);
  // runs.js declares its own list of runs; these stand in for the saved ones.
  vm.runInContext("savedRuns = " + JSON.stringify(runs), scope);
  return scope;
}
const run = (steps, time, extra = {}) => ({ kind: "pretrain", status: "Complete",
  summary: [["Last step", String(steps)], ["Run time", time]], ...extra });

test("durations read back as seconds", () => {
  const { parseDuration } = load([]);
  assert.equal(parseDuration("23 s"), 23);
  assert.equal(parseDuration("1 min 53 s"), 113);
  assert.equal(parseDuration("2 h 5 min"), 7500);
});

test("startup counts once: two runs of different lengths give it by difference", () => {
  const { trainingEstimate } = load([run(100, "23 s"), run(5, "14 s")]);
  const found = trainingEstimate("pretrain", () => true, 1000);
  assert.ok(Math.abs(found.perStep - 9 / 95) < 1e-9);
  assert.ok(Math.abs(found.startup - (23 - 100 * 9 / 95)) < 1e-9);
});

test("a run that kept its timing is used first", () => {
  const { trainingEstimate, estimateWords } = load([run(100, "23 s", { timing: { startup: 10, perStep: 0.125 } })]);
  const found = trainingEstimate("pretrain", () => true, 800);
  assert.equal(found.seconds, 110);
  assert.equal(estimateWords(found, 800), "About 1 min 50 s: 10 s to start, then 0.13 s a step");
});

test("each startup stage is named from what the trainer has printed", () => {
  const source = fs.readFileSync(path.join(__dirname, "../desktop/public/tools.js"), "utf8");
  const scope = {};
  vm.runInNewContext(source.slice(source.indexOf("function trainingStage"), source.indexOf("// The warmup the trainer picks"))
    + ";this.trainingStage = trainingStage", scope);
  const stage = output => scope.trainingStage("pretrain", output);
  assert.equal(stage(""), "Starting Python and loading the trainer…");
  assert.equal(stage("  [Memory] BS=16\n  Loading pre-tokenized dataset from x.bin..."), "Loading the data…");
  assert.equal(stage("  [Autotune] BS=16, accum=1: ok\n  [Autotune] BS=1, accum=16: ok"), "Trying batch sizes to find the fastest (2 tried so far)…");
  assert.equal(stage("  [Autotune] Selected BS=16"), "Compiling the model and running the first step…");
  assert.equal(stage("  [AR] Step      1/100 | Loss: 8.8"), null);
  assert.equal(scope.trainingStage("posttrain", "Sample before 1: {}\n"), "Asking the model before training, to compare after (1 so far)…");
});

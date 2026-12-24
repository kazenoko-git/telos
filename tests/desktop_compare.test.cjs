const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

function load() {
  const scope = { invoke: async () => [], element: () => ({}), button: () => ({}), uiIcon: () => ({}) };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../desktop/public/compare.js"), "utf8"), scope);
  return scope;
}
const comparison = (scores, suite = { id: "s", title: "S" }) => ({
  schema: "telos.desktop.comparison.v1", suites: [suite],
  models: Object.keys(scores).map(name => ({ name })),
  scores: Object.fromEntries(Object.entries(scores).map(([name, score]) => [name, { s: score }])),
});

test("a past comparison names its winner and score", () => {
  const { comparisonHeadline } = load();
  assert.equal(comparisonHeadline(comparison({ a: { correct: 3, total: 4 }, b: { correct: 1, total: 4 } })), "Best: a · 75% right");
  assert.equal(comparisonHeadline(comparison({ a: { mean_error: 0.2, naive_error: 1 }, b: { mean_error: 0.1, naive_error: 1 } })), "Best: b · 0.10 off");
});

test("a tie, or makers that make nothing real, has no winner", () => {
  const { comparisonHeadline } = load();
  assert.match(comparisonHeadline(comparison({ a: { correct: 2, total: 4 }, b: { correct: 2, total: 4 } })), /^No clear winner/);
  assert.match(comparisonHeadline(comparison({ a: { looks_real: 0, variety: 0 }, b: { looks_real: 0, variety: 0 } })), /^No clear winner/);
  assert.equal(comparisonHeadline(comparison({ a: { correct: 1, total: 2 } })), "a · 50% right");
});

const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

// compare.js runs in the app's shared scope; only its plain functions are used here.
function load() {
  const scope = { invoke: async () => [], element: () => ({}), button: () => ({}), uiIcon: () => ({}) };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../desktop/public/compare.js"), "utf8"), scope);
  return scope;
}

test("the odds of guessing so well are worked out exactly", () => {
  const { guessingChance } = load();
  assert.ok(Math.abs(guessingChance(10, 10) - 1 / 1024) < 1e-9);
  assert.ok(Math.abs(guessingChance(0, 5) - 1) < 1e-9);
  assert.ok(guessingChance(15, 20) < 0.05 && guessingChance(14, 20) > 0.05);
});

test("the verdict waits for enough picks and names each outcome", () => {
  const { spotVerdict } = load();
  assert.match(spotVerdict({ right: 5, total: 6 }), /Pick 4 more/);
  assert.match(spotVerdict({ right: 15, total: 20 }), /can tell its pictures/);
  assert.match(spotVerdict({ right: 11, total: 20 }), /cannot tell .* pass for real/);
  assert.match(spotVerdict({ right: 7, total: 12 }), /Not clear yet/);
  assert.match(spotVerdict({ right: 3, total: 20 }), /take its pictures for the real ones/);
});

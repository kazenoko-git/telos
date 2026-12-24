const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

function load() {
  const scope = {};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../desktop/public/model-about.js"), "utf8"), scope);
  return scope;
}
const fixture = { path: "/w/models/trl-internal-testing--tiny-Llama", hub: "trl-internal-testing/tiny-Llama", testModel: true };
const tunedFixture = { path: "/w/adapters/sft-tiny", testModel: true,
  tuned: { base: "tiny-Llama", steps: 10, basePath: "models/trl-internal-testing--tiny-Llama" } };
const brief = { path: "/w/checkpoints/ar-12m", steps: 5, trainedOn: "tiny-shakespeare" };
const longer = { path: "/w/checkpoints/ar-12m-2", steps: 100, trainedOn: "tiny-shakespeare" };
const qwen = { path: "/w/models/Qwen--Qwen3-0.6B", hub: "Qwen/Qwen3-0.6B" };

test("a line says where a model came from and what to expect", () => {
  const { modelAbout } = load();
  const items = [tunedFixture, fixture, longer];
  assert.equal(modelAbout(longer, items).text, "Trained here for 100 steps on tiny-shakespeare · a toy: expect text-shaped nonsense");
  assert.equal(modelAbout(tunedFixture, items).text,
    "Fine-tuned here from tiny-Llama for 10 steps · its base is a test model with random weights: expect noise");
  assert.equal(modelAbout(qwen, [qwen]).text, "From Hugging Face · Qwen/Qwen3-0.6B");
  assert.equal(modelAbout(qwen, [qwen]).grade, "real");
});

test("the Playground opens with the best trained model, not the newest test model", () => {
  const { bestModel } = load();
  const all = () => true;
  assert.equal(bestModel([tunedFixture, brief, longer, fixture], all), longer);
  assert.equal(bestModel([tunedFixture, longer, qwen], all), qwen);
  assert.equal(bestModel([tunedFixture, fixture], all), tunedFixture);
});

const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const tools = {};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../desktop/public/tools.js"), "utf8"), tools);

test("preview tracks missing training inputs and choices", () => {
  const fields = {checkpoint:" ", method:"sft", finetune:"lora", hardware:"auto", "max-steps":"1"};
  const plan = tools.trainingPlan("posttrain", fields);
  assert.equal(plan.missing.length, 2);
  assert.equal(plan.summary, "SFT · LORA · 1 step · Auto hardware");
  assert.equal(tools.trainingPlan("posttrain", {...fields, data:"a", checkpoint:"b"}).missing.length, 0);
});
test("pretraining distinguishes YAML defaults from explicit overrides", () => {
  const fields = {config:"a.yaml", hardware:"mlx"};
  assert.match(tools.trainingPlan("pretrain", fields).summary, /Steps from YAML/);
  const result = tools.trainingPlan("pretrain", {...fields,"max-steps":"50","warmup-steps":"5"});
  assert.equal(result.missing.length, 0);
  assert.match(result.summary, /50 steps · MLX · 5 warmup steps/);
});

test("automatic pretraining needs tokens or a practice selection, never YAML", () => {
  assert.equal(tools.trainingPlan("pretrain", {}).missing[0][0], "data");
  const practice = tools.trainingPlan("pretrain", {source:"synthetic"});
  assert.equal(practice.missing.length, 0);
  assert.match(practice.summary, /5 steps/);
});

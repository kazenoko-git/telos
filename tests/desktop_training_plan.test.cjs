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

test("switching compute keeps images, storage and inputs with each provider", () => {
  const ctx = {activeTool:"pretrain", showTool() {}};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../desktop/public/connections.js"), "utf8"), ctx);
  const state = {fields:{data:"local.bin"}};
  ctx.chooseCompute(state, "Modal");
  Object.assign(state.compute, {image:"team/image",volume:"my-volume"});
  state.fields.data = "/work/train.bin";
  ctx.chooseCompute(state, "Hugging Face");
  assert.equal(state.compute.image, "");
  assert.equal(state.compute.volume, "");
  assert.equal(state.fields.data, undefined);
  state.compute.volume = "user/bucket";
  ctx.chooseCompute(state, "");
  assert.equal(state.fields.data, "local.bin");
  ctx.chooseCompute(state, "Modal");
  assert.equal(state.compute.image, "team/image");
  assert.equal(state.compute.volume, "my-volume");
  assert.equal(state.fields.data, "/work/train.bin");
});

test("prepared tokens open a new local pretraining draft without starting a job", () => {
  const tab = {id:"new"};
  const ctx = {
    browserTabs:[tab], currentTab:tab.id,
    openBrowserTab(view) { assert.equal(view, "Training"); },
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../desktop/public/tools.js"), "utf8"), ctx);
  ctx.showTool = tool => assert.equal(tool, "pretrain");
  ctx.openPreparedTokens("data/custom.bin");
  assert.equal(tab.tasks.get("pretrain").fields.data, "data/custom.bin");
  assert.equal(tab.tasks.get("pretrain").fields.source, "tokens");
});

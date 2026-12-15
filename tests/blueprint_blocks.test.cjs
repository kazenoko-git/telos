const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const blocks = {};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../desktop/public/blocks.js"), "utf8"), blocks);

test("insert on one branch, move to a named output and unplug", () => {
  const graph = {
    nodes: [{id:"sum", inputs:["split:left","split:right"]}],
    outputs: {result:"sum", skip:"split:left"},
  };
  const block = {id:"drop", inputs:[""]};
  blocks.insertBlock(graph, block, "sum", 0, "drop");
  assert.equal(block.inputs[0], "split:left");
  assert.deepEqual(graph.nodes[1].inputs, ["drop","split:right"]);
  assert.equal(graph.outputs.skip, "split:left");
  blocks.unplugBlock(graph, block);
  blocks.insertBlock(graph, block, "$outputs", "result", "drop");
  assert.equal(block.inputs[0], "sum");
  assert.equal(graph.outputs.result, "drop");
  blocks.unplugBlock(graph, block);
  assert.deepEqual(graph.nodes[0].inputs, ["split:left","split:right"]);
  assert.deepEqual(graph.outputs, {result:"sum", skip:"split:left"});
});

test("channel changes pass through activations and stop at a convolution", () => {
  const graph = {nodes: [
    {id:"act",op:"relu",inputs:["encoder"],params:{}},
    {id:"dec",op:"conv1d",inputs:["act"],params:{in_channels:8,out_channels:1}},
    {id:"other",op:"conv1d",inputs:["other_input"],params:{in_channels:8}},
  ]};
  blocks.matchWidths(graph,"encoder","in_channels",8,12);
  assert.equal(graph.nodes[1].params.in_channels,12);
  assert.equal(graph.nodes[1].params.out_channels,1);
  assert.equal(graph.nodes[2].params.in_channels,8);
});

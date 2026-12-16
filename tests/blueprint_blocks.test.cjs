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

test("color guide follows the current blocks, including undo and a direct classifier", () => {
  const guide = {};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../desktop/public/learn.js"), "utf8"), guide);
  const graph = {nodes: []};
  const next = () => guide.colorStep(graph);
  assert.equal(next().width, 12);
  graph.nodes.push({op:"linear", params:{out_features:12}});
  assert.equal(next().op, "relu");
  graph.nodes.push({op:"relu", params:{}});
  assert.equal(next().width, 3);
  const scores = {op:"linear", params:{out_features:3}};
  graph.nodes.push(scores);
  assert.equal(next(), null);
  graph.nodes.pop();
  assert.equal(next().op, "linear");
  graph.nodes = [scores];
  assert.equal(next(), null);
});

test("dropping on an existing wire preserves other branches and labels output ports", () => {
  const moving = {id:"encode", inputs:["audio"]};
  const graph = {nodes:[moving, {id:"act", inputs:["encode"]}], outputs:{skip:"encode", prediction:"act"}};
  blocks.activeGraph = () => graph;
  blocks.$ = () => ({});
  const destination = (socket, index) => blocks.stackDestination({dataset:{socket,index}}, moving);
  assert.equal(destination("encode", 0), null);
  assert.equal(destination("act", 0), null);
  assert.equal(destination("$outputs", "skip"), null);
  assert.equal(destination("$outputs", "prediction"), "Return prediction");
  assert.equal(destination(), "Start a stack");
});

test("Escape cancels a drag including the palette click on release", () => {
  const listeners = new Map();
  blocks.window = {
    addEventListener: (type, listener) => listeners.set(type, listener),
    removeEventListener: type => listeners.delete(type),
  };
  const ghost = {style:{}, remove() { this.isConnected = false; }};
  blocks.element = () => ghost;
  blocks.document = {
    body:{append(el) { el.isConnected = true; }},
    elementFromPoint: () => null,
  };
  blocks.$ = () => ({getBoundingClientRect: () => ({top:0,bottom:200})});
  blocks.activeGraph = () => ({outputs:{out:"node"}});
  blocks.stackDrag({button:0, target:{closest:()=>null}, pointerId:1, clientX:0, clientY:0}, "Linear", assert.fail);
  listeners.get("pointermove")({pointerId:1, clientX:20, clientY:60});
  assert.equal(ghost.isConnected, true);
  listeners.get("keydown")({type:"keydown",key:"Escape",preventDefault(){},stopImmediatePropagation(){}});
  assert.equal(ghost.isConnected, false);
  let suppressed = false;
  listeners.get("click")({detail:1,stopImmediatePropagation(){ suppressed = true; }});
  assert.equal(suppressed, true);
  assert.equal(listeners.size, 0);
});

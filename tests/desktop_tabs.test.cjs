const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");

test("launcher filters and tool scroll positions stay with their tabs", () => {
  const nodes = {};
  const context = {
    activeView: undefined, Event,
    $: id => nodes[id] ??= { querySelector(){}, setAttribute(){}, removeAttribute(){}, focus(){}, dispatchEvent(){}, scrollTop: 0 },
    closeOpenPicker(){}, refreshResearch(){},
    hideWorkspace(){ context.activeView = undefined; },
    showWorkspace(view){ context.activeView = view; }
  };
  vm.runInNewContext(fs.readFileSync(require.resolve("../desktop/public/workspace-tabs.js"), "utf8") + `
    renderBrowserTabs = () => {};
    browserTabs = ["New tab","New tab","Training","Datasets"].map((view,id) => ({id,view}));
  `, context);
  const select = context.selectBrowserTab;
  select(0);
  nodes["workspace-search"].value = "dataset";
  select(1);
  assert.equal(nodes["workspace-search"].value, "");
  select(0);
  assert.equal(nodes["workspace-search"].value, "dataset");
  context.openBrowserTab("Training");
  nodes["task-view"].scrollTop = 380;
  select(3);
  assert.equal(nodes["task-view"].scrollTop, 0);
  select(0);
  assert.equal(nodes["task-view"].scrollTop, 380);
});

test("links reuse a workspace's tab unless its job is still running", () => {
  const nodes = {};
  const context = {
    activeView: undefined, Event,
    $: id => nodes[id] ??= { querySelector(){}, setAttribute(){}, removeAttribute(){}, focus(){}, dispatchEvent(){}, scrollTop: 0 },
    crypto, closeOpenPicker(){}, refreshResearch(){}, taskState(tab){ return tab.state ??= { fields: {} }; },
    hideWorkspace(){ context.activeView = undefined; },
    showWorkspace(view){ context.activeView = view; }
  };
  vm.runInNewContext(fs.readFileSync(require.resolve("../desktop/public/workspace-tabs.js"), "utf8") + `
    renderBrowserTabs = () => {};
    browserTabs = [{id:0,view:"Library"},{id:1,view:"Playground"}];
  `, context);
  const tabs = () => JSON.parse(vm.runInNewContext("JSON.stringify(browserTabs.map(tab => tab.view))", context));
  context.selectBrowserTab(0);
  context.openBrowserTab("Playground");
  assert.deepEqual(tabs(), ["Library", "Playground"]);
  assert.equal(vm.runInNewContext("currentTab", context), 1);
  vm.runInNewContext("browserTabs[1].runStatus = 'Running'", context);
  context.selectBrowserTab(0);
  context.openBrowserTab("Playground");
  assert.deepEqual(tabs(), ["Library", "Playground", "Playground"]);
  context.openBrowserTab("New tab");
  context.openBrowserTab("Library");
  assert.deepEqual(tabs(), ["Library", "Playground", "Playground", "Library"]);
});

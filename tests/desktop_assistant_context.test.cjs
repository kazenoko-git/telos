const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

function fixture() {
  const state = {fields: {}, compute: {provider: ""}, run: {status:"Complete", output:"local metrics", log:"local"}};
  const section = {open:false};
  const input = {value:"10", closest:()=>section, dispatchEvent(){}, parentElement:{querySelector(){}},focus(){}};
  const ui = {
    currentTaskState:()=>state, browserTabs:[{id:1}], currentTab:1, activeTool:"pretrain", activeView:"Training",
    desktopTools:{pretrain:{fields:["max-steps","params"].map(key=>({kind:"number",key,choices:[]}))}},
    $:id=>id.endsWith("params")?{disabled:true,value:"12M"}:input,
    button:(name,click)=>({click}), element:()=>({append(...children){this.children=children},replaceChildren(){}}),
    Event:class {}, researchContext(){}
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,"../desktop/public/assistant.js"),"utf8"),ui);
  const answer = ui.element();
  ui.reviewEdit(ui.assistantTarget(),{key:"max-steps",value:"20"},answer,{});
  return {ui,state,input,section,apply:answer.children[0].children[2].click};
}

test("switching compute isolates logs and invalidates pending edits even with identical fields",()=>{
  const {ui,state,input,apply}=fixture();
  assert.equal(ui.assistantTarget().output,"local metrics");
  state.compute.provider="Modal";
  const target=ui.assistantTarget();
  assert.equal(target.context.fields.hardware,"cuda");
  assert.equal(target.context.compute,"Modal");
  assert.equal(target.context.status,undefined);
  assert.equal(target.output,undefined);
  apply();
  assert.equal(input.value,"10");
});

test("disabled settings stay private and approval reveals the edited override",()=>{
  const {ui,input,section,apply}=fixture();
  assert.equal(ui.assistantTarget().context.fields.params,undefined);
  apply();
  assert.equal(input.value,"20");
  assert.equal(section.open,true);
});

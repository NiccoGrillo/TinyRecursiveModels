const assert = require("node:assert/strict");
const doc = {}, actions = {};
function element(id, props={}) {
  const x = {id, hidden:false, dataset:{}, focus(){}, setAttribute(k,v){this[k]=v},
    removeAttribute(k){delete this[k]}, addEventListener(k,f){this[k]=f}, ...props};
  doc[id]=x;
  return x;
}
function link(hash, main=true) {
  return element(hash,{hash,closest(){return main}});
}
const pages=["benchmark","c6","mix","next","matched"].map(x=>element(x));
const nav=["#benchmark","#mix1","#cooperative/c6","#next"].map(x=>link(x));
const subnav=["#cooperative/c6","#cooperative/repeats","#cooperative/coverage"].map(x=>link(x,false));
const buttons=["4+4","7+1"].map(choice=>element(choice,{dataset:{choice}}));
const data=buttons.flatMap(({dataset:{choice:mix}})=>["strict","exact"].map(metric=>element(mix+metric,{dataset:{mix,metric}})));
const target=element("target",{value:"exact"});
["content","repeats","rescue"].forEach(x=>element(x));
const document={getElementById(id){return doc[id]},querySelector(){return nav.find(x=>x["aria-current"])},
  querySelectorAll(s){return {"[data-choice]":buttons,"[data-mix]":data,"[data-page]":pages,"nav a, .subnav a":[...nav,...subnav]}[s]}};
const window={addEventListener(k,v){actions[k]=v},scrollTo(){}};
const location={hash:"",replace(v){this.url=v}};
/* APP */
function go(hash) { location.hash=hash; actions.hashchange(true); }
assert.equal(doc.benchmark.hidden,false);
go("#cooperative/repeats");
assert.equal(doc.c6.hidden,false);
assert.equal(doc.repeats.hidden,false);
assert.equal(doc.rescue.hidden,true);
go("#cooperative/c6");
assert.equal(doc.repeats.hidden,true);
go("#cooperative/coverage");
assert.equal(doc.mix.hidden,false);
buttons[1].click();
target.value="strict";
target.change();
assert.deepEqual(data.filter(x=>!x.hidden).map(x=>x.id),["7+1strict"]);
go("#mix1");
assert.equal(doc.matched.hidden,false);
go("#next");
assert.equal(doc.next.hidden,false);
go("#study/sudoku/training");
assert.equal(location.url,"Parallel-Hypotheses-Archive.html#study/sudoku/training");

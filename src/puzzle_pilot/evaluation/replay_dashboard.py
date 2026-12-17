"""Standalone evaluation charts and recorded-replay interface."""

REPLAY_STYLES = """
:root{color-scheme:dark;--bg:#10141c;--panel:#171e2a;--edge:#354257;--ink:#ecf3fb;
--muted:#a6b7ca;--cyan:#69d6cd;--blue:#80afff;--warn:#ff9b83;--accent:#b8a8f7}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 "Segoe UI",system-ui,sans-serif} main{max-width:1370px;margin:auto;padding:36px}
h1,h2,h3,p{margin:0} h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.04em}
h2{font-size:23px;letter-spacing:-.02em} h3{font-size:17px}
.sub,.help,small{color:var(--muted)} .sub{margin-top:5px}
section{margin-top:28px} .stats,.charts,.replay{display:grid;gap:13px;margin-top:12px}
.stats{grid-template-columns:repeat(auto-fit,minmax(125px,1fr))}
.charts{grid-template-columns:repeat(2,minmax(0,1fr))}
.replay{grid-template-columns:minmax(0,1.2fr) minmax(255px,1fr);align-items:start}
.card,.panel{background:var(--panel);border:1px solid var(--edge);border-radius:12px;
padding:15px;min-width:0} .card small{display:block}.card strong{font-size:21px;color:var(--cyan)}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:12px}
button,select{font:inherit;background:#232e40;color:var(--ink);border:1px solid var(--edge);
border-radius:6px;padding:6px 9px;max-width:100%}
button:hover:not(:disabled){background:#2b4057} button:disabled{opacity:.5}
:focus-visible{outline:2px solid var(--cyan);outline-offset:2px}
svg.board{display:block;width:min(100%,565px);height:auto;margin:0 auto}
.board text{font-size:10px;font-weight:600;fill:#ecf3fb}
.board .coordinate{fill:#b5c4d4;font-size:11px}
.details dl{display:grid;grid-template-columns:auto 1fr;gap:6px 12px}
.details dt{color:var(--muted)} .details dd{margin:0;font-variant-numeric:tabular-nums}
.toggles{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:13px 0}
input{accent-color:var(--cyan)} #error{color:var(--warn);margin-top:8px}
.data-table{overflow-x:auto;margin-top:12px}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--edge);padding:8px 10px;text-align:right}
thead th{color:var(--muted);font-size:13px} th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:0} .chart{display:grid;gap:7px;margin-top:10px}
.bar-row{display:grid;grid-template-columns:minmax(90px,140px) 1fr minmax(48px,auto);
align-items:center;gap:9px;font-variant-numeric:tabular-nums;min-width:0}
.track{height:10px;background:#263346;border-radius:12px;overflow:hidden}
.fill{height:100%;border-radius:12px;background:var(--cyan)}
.bar-row:focus .track,.bar-row:hover .track{outline:1px solid #c6dfed}
.chart-detail{color:var(--muted);min-height:42px;margin-top:8px;font-size:13px}
.interval-row{display:grid;grid-template-columns:minmax(100px,1fr) 1.6fr;
gap:8px;align-items:center;margin-top:8px}.interval-row svg{display:block;width:100%}
#puzzle{min-width:0} .help{margin-top:8px;font-size:13px}
@media(max-width:800px){main{padding:20px}.replay,.charts{grid-template-columns:1fr}}
@media(max-width:430px){main{padding:13px}.bar-row{grid-template-columns:103px 1fr 50px}
.controls label{display:grid;gap:3px}.panel,.card{padding:11px}}
"""

REPLAY_DRAWING = """
const palette=["#315c85","#673f70","#2d675c","#80523d","#7a3f5a","#465686","#696235","#386678"];
function queen(board,x,y,w){
  const shape="M 1 3 L 7 8 L 12 1 L 17 8 L 23 3 L 20 16 L 4 16 Z M 4 20 H 20";
  const mark=svg(board,"g",{transform:"translate("+(x+.24*w)+" "+(y+.25*w)+") scale("+w/46+")",
    class:"queen"});
  svg(mark,"path",{d:shape,fill:"#f8fafc",stroke:"#111827","stroke-width":1.15,
    "stroke-linejoin":"round","stroke-linecap":"round"});
}
function coordinate(action,size){
  return action===null?"—":"R"+(Math.floor(action/size)+1)+" C"+(action%size+1)+" · ID "+action;
}
function drawReplayBoard(board,t,step,options){
  const n=t.size,w=384/n,offset=30,m=t.steps[step],first=t.first_error,selected=m.selected;
  const bad=options.highlight&&first&&step>=first.depth;
  const solution=options.solution?new Set(t.reference):new Set();
  const legal=new Set(m.legal), placed=new Set(m.placed);
  board.setAttribute("aria-label","Replay state "+step+" of "+(t.steps.length-1)+", "+m.status);
  for(let i=0;i<n;i++){
    svg(board,"text",{x:offset+(i+.5)*w,y:20,class:"coordinate","text-anchor":"middle"},i+1);
    svg(board,"text",{x:18,y:offset+(i+.55)*w,class:"coordinate","text-anchor":"middle"},i+1);
  }
  for(let row=0;row<n;row++)for(let col=0;col<n;col++){
    const a=row*n+col,x=offset+col*w,y=offset+row*w,region=t.regions[row][col];
    const cell=svg(board,"g",{"data-action":a});
    svg(cell,"rect",{x,y,width:w,height:w,fill:palette[region%palette.length],
      stroke:"#bbc9db","stroke-opacity":.25,"stroke-width":.7});
    const prob=m.probabilities&&m.probabilities[a];
    if(options.heat&&prob>0){
      svg(cell,"rect",{x:x+1,y:y+1,width:w-2,height:w-2,fill:"#20b6b3",
        opacity:.18+.82*Math.sqrt(prob),class:"heat"});
      svg(cell,"text",{x:x+w/2,y:y+w*.60,"text-anchor":"middle"},(prob*100).toFixed(0)+"%");
    }
    if(options.legal&&legal.has(a)){
      svg(cell,"circle",{cx:x+7,cy:y+7,r:2.5,fill:"#e8f9ff",class:"legal"});
    }
    if(solution.has(a)){
      svg(cell,"rect",{x:x+4,y:y+4,width:w-8,height:w-8,rx:4,fill:"none",
        stroke:"#ffdc75","stroke-dasharray":"5 3","stroke-width":2,class:"reference"});
    }
    if(placed.has(a))queen(cell,x,y,w);
    if(a===selected||(bad&&a===first.selected)){
      svg(cell,"rect",{x:x+2,y:y+2,width:w-4,height:w-4,rx:4,fill:"none",
        stroke:bad&&a===first.selected?"#ff9b83":"#aeeeff","stroke-width":3,
        class:bad&&a===first.selected?"first-error":"selected"});
    }
    svg(cell,"title",{},coordinate(a,n)+(prob!=null?" · "+pct(prob):""));
  }
  for(let row=0;row<n;row++)for(let col=0;col<n;col++){
    const x=offset+col*w,y=offset+row*w,region=t.regions[row][col];
    if(row>0&&t.regions[row-1][col]!==region)
      svg(board,"line",{x1:x,x2:x+w,y1:y,y2:y,stroke:"#eef3f9","stroke-width":2});
    if(col>0&&t.regions[row][col-1]!==region)
      svg(board,"line",{x1:x,x2:x,y1:y,y2:y+w,stroke:"#eef3f9","stroke-width":2});
  }
  svg(board,"rect",{x:offset,y:offset,width:384,height:384,fill:"none",stroke:"#eef3f9"});
}
"""

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PuzzlePilot AI | Held-out evaluation</title>
<style>__REPLAY_STYLES__</style>
</head>
<body>
<main>
<header><h1>Held-out evaluation</h1><p id="model" class="sub"></p></header>
<div class="stats" id="stats"></div>
<section aria-labelledby="replay-heading">
<h2 id="replay-heading">Puzzle replay</h2>
<div class="controls">
<label>Outcome <select id="outcome"><option value="all">All outcomes</option>
<option value="solved">Solved</option><option value="failed">Failed</option></select></label>
<label>Board size <select id="size"><option value="all">All sizes</option></select></label>
<label>Puzzle <select id="puzzle"></select></label>
</div>
<div class="replay">
<div class="panel"><svg id="board" class="board" viewBox="0 0 420 420" role="img"
aria-label="Puzzle regions and recorded queen placements"></svg></div>
<div class="panel details">
<h3 id="episode"></h3>
<div class="controls">
<button id="prev" type="button">Previous step</button>
<button id="next" type="button">Next step</button>
<button id="play" type="button">Play</button>
<button id="pause" type="button">Pause</button>
<button id="reset" type="button">Reset</button>
</div>
<div class="toggles">
<label><input type="checkbox" id="heat" checked> Probability heatmap</label>
<label><input type="checkbox" id="legal"> Legal actions</label>
<label><input type="checkbox" id="solution"> Reference solution</label>
<label><input type="checkbox" id="highlight" checked> First-error highlight</label>
</div>
<dl id="step-info" aria-live="polite"></dl>
<p id="error" aria-live="polite"></p>
<p class="help" id="overlay" hidden>Reference solution overlay shows the hidden answer in dashed
yellow outlines. The policy received only observable features and the legal mask.</p>
</div>
</div>
</section>
<section aria-labelledby="result-heading">
<h2 id="result-heading">Test results</h2>
<div class="data-table panel" id="policies"></div>
<p class="help">Randomized baselines use 100 trials per puzzle. Rates give each puzzle equal
weight. Action accuracy uses exact conditional expectations for randomized choices.</p>
<div id="charts" class="charts"></div>
<div class="panel data-table" id="groups"></div>
</section>
</main>
<script type="application/json" id="data">__EVALUATION_DATA__</script>
<script>
"use strict";
const get = id => document.getElementById(id);
const d = JSON.parse(get("data").textContent);
const {results, summary, identity, intervals, failures, replays} = d;
const labels={trained:"Frozen model",initial:"Untrained seed 42",random:"Uniform legal",
first:"First legal",singleton:"Singleton-first",forced:"Forced-move-first"};
const pct=v=>v==null?"—":(100*v).toFixed(2)+"%";
const pp=v=>v==null?"—":(v>0?"+":"")+(100*v).toFixed(2)+" pp";
const ci=(v,format=pct)=>v==null?"—":v.map(format).join(" to ");
const add=(parent,tag,value)=>{
  const n=document.createElement(tag);
  if(value!==undefined)n.textContent=value;
  parent.append(n);return n;
};
const svg=(parent,tag,attrs,value)=>{
  const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
  if(value!==undefined)n.textContent=value;
  parent.append(n);return n;
};
get("model").textContent=identity.model.name+" · Epoch "+identity.epoch+" · Dataset v0.1 test";
const s=summary.test, r=results.policies.trained;
for(const [label,value] of [
  ["Parameters",identity.parameter_count.toLocaleString()],["Action accuracy",pct(s.top1_accuracy)],
  ["Puzzle solve rate",pct(r.solve_rate)],["Solved puzzles",results.solved+"/"+r.distinct_puzzles],
  ["Median inference",results.timing.median_forward_ms.toFixed(2)+" ms"],
  ["Invalid episodes",pct(r.invalid_action_rate)],
  ["vs. forced-move-first",pp(summary.primary_comparison.estimate)],
  ["95% paired interval",ci(summary.primary_comparison.ci95,pp)]
]){
  const card=add(get("stats"),"div");card.className="card";
  add(card,"small",label);add(card,"strong",value);
}
function table(id,heads,rows){
  const t=add(get(id),"table"), hr=add(add(t,"thead"),"tr"), body=add(t,"tbody");
  heads.forEach(h=>add(hr,"th",h).scope="col");
  rows.forEach(row=>{
    const tr=add(body,"tr");row.forEach(v=>add(tr,"td",v));
  });
}
table("policies",["Policy","Puzzles","Episodes","Top-1","Mixed","Empty","Solve","Dead end",
  "Invalid","Mean moves"],Object.entries(results.policies).map(([name,p])=>[
  labels[name],p.distinct_puzzles,p.episodes,pct(p.all.top1_accuracy),pct(p.mixed_choice.top1_accuracy),
  pct(p.empty.top1_accuracy),pct(p.solve_rate),pct(p.dead_end_rate),pct(p.invalid_action_rate),
  p.mean_moves.toFixed(2)
]));
const groups={empty:"Empty board",mixed_choice:"Mixed choice",singleton:"Singleton available",
  no_singleton:"No singleton",forced:"Forced move available",no_forced:"No forced move"};
table("groups",["State group","States","Top-1","Top-3","Correct mass","Top-1 95% interval"],
  Object.entries(groups).map(([key,label])=>{
    const m=results.states[key];
    return [label,m.samples,pct(m.top1_accuracy),pct(m.top3_accuracy),pct(m.correct_mass),
      ci(intervals.groups[key].top1_accuracy.ci95)];
  }));
function chart(title){
  const panel=add(get("charts"),"article");panel.className="panel";
  add(panel,"h3",title);
  const plot=add(panel,"div");plot.className="chart";
  const detail=add(panel,"div");detail.className="chart-detail";
  detail.setAttribute("aria-live","polite");
  return {plot,detail};
}
function bars(title, values, format=pct, max=1){
  const {plot,detail}=chart(title);
  function inspect(name,value,context){
    detail.textContent=name+" · "+format(value)+(context?" · "+context:"");
  }
  values.forEach(([name,v,context])=>{
    const row=add(plot,"div");row.className="bar-row";row.tabIndex=0;
    add(row,"span",name);
    const track=add(row,"div");track.className="track";
    const fill=add(track,"div");fill.className="fill";fill.style.width=(100*(v||0)/max)+"%";
    add(row,"span",format(v));
    for(const event of ["focus","pointerenter"]){
      row.addEventListener(event,()=>inspect(name,v,context));
    }
  });
  if(values.length)inspect(...values[0]);
}
bars("Baseline policy comparison",
  Object.entries(results.policies).map(([key,p])=>[labels[key],p.solve_rate,
    p.distinct_puzzles+" puzzles · "+p.episodes+" episodes"]));
bars("Solve rate by board size",Object.entries(results.by_size).map(([size,value])=>[
  size+" × "+size,value.trained.solve_rate,
  "Forced-move-first "+pct(value.forced.solve_rate)
]));
const depth=Object.entries(results.states).filter(([key])=>key.startsWith("depth_"));
bars("Action accuracy by depth",depth.map(([key,v])=>[key.slice(6)+" placed",
  v.top1_accuracy,v.samples+" states"]));
const counts=Object.entries(failures.failure_depth_counts);
bars("First failure depth",counts.map(([key,v])=>[key+" placed",v,"Failed puzzles"]),
  v=>String(v),Math.max(1,...counts.map(([,v])=>v)));
bars("Correct probability mass",depth.map(([key,v])=>[key.slice(6)+" placed",
  v.correct_mass,v.samples+" states"]));
bars("Validation and test",[
  ["Validation top-1",summary.validation.states.top1_accuracy,"600 states"],
  ["Test top-1",s.top1_accuracy,s.samples+" states"],
  ["Validation solve",summary.validation.rollout.solve_rate,"50 puzzles"],
  ["Test solve",r.solve_rate,r.distinct_puzzles+" puzzles"]
]);
const uncertainty=chart("Paired solve differences and 95% intervals");
const pairs=Object.entries(intervals.paired_solve);
const bound=Math.max(.1,...pairs.flatMap(([,p])=>[Math.abs(p.ci95[0]),Math.abs(p.ci95[1])]));
const position=v=>104+98*v/bound;
for(const [key,p] of pairs){
  const line=add(uncertainty.plot,"div");line.className="interval-row";line.tabIndex=0;
  add(line,"span",labels[key]+" "+pp(p.estimate));
  const axis=svg(line,"svg",{viewBox:"0 0 208 23",role:"img","aria-label":ci(p.ci95,pp)});
  svg(axis,"line",{x1:104,x2:104,y1:1,y2:22,stroke:"#8092a8"});
  svg(axis,"line",{x1:position(p.ci95[0]),x2:position(p.ci95[1]),y1:11,y2:11,
    stroke:"#69d6cd","stroke-width":3});
  svg(axis,"circle",{cx:position(p.estimate),cy:11,r:4,fill:"#ecf3fb"});
  for(const event of ["focus","pointerenter"])line.addEventListener(event,()=>{
    uncertainty.detail.textContent=labels[key]+" · "+ci(p.ci95,pp)+" · "+
      p.primary_favored+" favor model, "+p.comparison_favored+" favor baseline, "+p.equal+" ties";
  });
}
uncertainty.detail.textContent="Frozen model minus baseline · Zero is the center line.";
const bounds=chart("Frozen model confidence intervals");
for(const [label,estimate,range] of [
  ["Solve rate · Wilson",r.solve_rate,intervals.wilson_solve_ci95],
  ["Solve rate · puzzle bootstrap",r.solve_rate,intervals.solve.ci95],
  ["Action accuracy · puzzle bootstrap",s.top1_accuracy,intervals.groups.all.top1_accuracy.ci95],
  ["Correct mass · puzzle bootstrap",s.correct_mass,intervals.groups.all.correct_mass.ci95]
]) add(bounds.plot,"div",label+" · "+pct(estimate)+" · "+ci(range));

__REPLAY_DRAWING__
const registry=Object.entries(replays).map(([id,trace],i)=>[id,trace,i+1]);
const sizeSelect=get("size"), puzzleSelect=get("puzzle"), outcome=get("outcome");
[...new Set(registry.map(([,t])=>t.size))].sort((a,b)=>a-b).forEach(n=>{
  add(sizeSelect,"option",n+" × "+n).value=n;
});
let current=null, step=0, timer=null;
function stop(){
  if(timer!==null)clearInterval(timer);
  timer=null;
}
function filter(){
  stop();step=0;
  const old=puzzleSelect.value;
  puzzleSelect.replaceChildren();
  const candidates=registry.filter(([,t])=>
    (sizeSelect.value==="all"||String(t.size)===sizeSelect.value)&&
    (outcome.value==="all"||(t.status==="SOLVED")===(outcome.value==="solved")));
  for(const [id,t,i] of candidates){
    add(puzzleSelect,"option","Puzzle "+i+" · "+t.size+"×"+t.size+" · "+
      (t.status==="SOLVED"?"Solved":"Failed")).value=id;
  }
  if(candidates.some(([id])=>id===old))puzzleSelect.value=old;
  current=replays[puzzleSelect.value]||null;
  render();
}
function render(){
  const board=get("board"), info=get("step-info");
  board.replaceChildren();info.replaceChildren();
  get("overlay").hidden=!current||!get("solution").checked;
  get("prev").disabled=!current||step===0;
  get("next").disabled=!current||step===current.steps.length-1;
  get("play").disabled=!current||timer!==null;
  get("pause").disabled=timer===null;
  get("reset").disabled=!current;
  if(!current){
    get("episode").textContent="No puzzles match these filters";get("error").textContent="";return;
  }
  const t=current,n=t.size,m=t.steps[step],first=t.first_error;
  const selected=m.selected, failed=t.status!=="SOLVED";
  const bad=get("highlight").checked&&first&&step>=first.depth;
  get("episode").textContent=(failed?"Dead end":"Solved")+" · "+n+" × "+n+" · "+t.moves+" moves";
  drawReplayBoard(board,t,step,{
    heat:get("heat").checked,legal:get("legal").checked,
    solution:get("solution").checked,highlight:get("highlight").checked
  });
  for(const [label,value] of [
    ["State",(step+1)+" / "+t.steps.length],["Queens placed",m.placed.length],
    ["Board status",m.status.replaceAll("_"," ").toLowerCase()],
    ["Selected action",coordinate(selected,n)],
    ["Selected probability",selected===null?"—":pct(m.probabilities[selected])],
    ["Legal actions",m.legal.length],["Puzzle ID",puzzleSelect.value.slice(0,12)]
  ]){add(info,"dt",label);add(info,"dd",value);}
  get("error").textContent=!bad?"":step===first.depth?
    "First incorrect decision. This placement leaves no solution under placement-only rules.":
    "The first incorrect placement has already made this board unsolvable without removal.";
}
function move(delta){
  if(!current)return;
  step=Math.max(0,Math.min(current.steps.length-1,step+delta));
  if(step===current.steps.length-1)stop();
  render();
}
outcome.addEventListener("change",filter);sizeSelect.addEventListener("change",filter);
puzzleSelect.addEventListener("change",()=>{
  stop();step=0;current=replays[puzzleSelect.value]||null;render();
});
get("prev").addEventListener("click",()=>{stop();move(-1);});
get("next").addEventListener("click",()=>{stop();move(1);});
get("reset").addEventListener("click",()=>{stop();step=0;render();});
get("pause").addEventListener("click",()=>{stop();render();});
get("play").addEventListener("click",()=>{
  if(!current||timer!==null)return;
  if(step===current.steps.length-1)step=0;
  timer=setInterval(()=>move(1),800);render();
});
for(const name of ["heat","legal","solution","highlight"]){
  get(name).addEventListener("change",render);
}
filter();
</script>
</body>
</html>
""".replace("__REPLAY_STYLES__", REPLAY_STYLES).replace("__REPLAY_DRAWING__", REPLAY_DRAWING)

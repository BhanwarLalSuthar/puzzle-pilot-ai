"""Self-contained distribution comparison and training-only trajectory explorer."""

import json
from pathlib import Path

from puzzle_pilot.training.run_files import atomic_text, write_json

from .phase6_quality import analyze_development, training_collection
from .phase6_sources import PILOT
from .storage import read_json


def render_quality(path: Path, data: dict) -> None:
    """Escape the inert embedded JSON and publish one portable file."""
    encoded = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    atomic_text(path, HTML.replace("__QUALITY_DATA__", encoded))


def generate_quality_report(dataset: Path, directory: Path) -> Path:
    """Compare development shards, reconcile provenance, and generate the report."""
    build = read_json(directory / "build_summary.json")
    manifest = read_json(dataset / "manifest.json")
    if not build["deep_verified"] or build["manifest"] != manifest:
        raise ValueError("Report generation requires the verified dataset from the recorded build")
    old = analyze_development(PILOT)
    new = analyze_development(dataset)
    collection, replays = training_collection(dataset)
    expected = read_json(dataset / "statistics.json")["training_collection"]
    if (
        collection["stratified"] != expected["stratified_states"]
        or collection["policy"] != expected["policy_states"]
        or collection["overlap"] != expected["overlap"]
        or collection["interventions"] != expected["interventions"]
        or collection["distinct_final"] != expected["training_states"]
        or len(replays) != new["by_split"]["train"]["puzzles"]
    ):
        raise ValueError("Report collection totals differ from the verified dataset")
    generation = read_json(dataset / "statistics.json")["generation"]
    throughput = {
        size: {
            "puzzles": sum(g["accepted"] for g in entry["groups"] if g["split"] != "test"),
            "candidates": sum(g["attempts"] for g in entry["groups"] if g["split"] != "test"),
            "seconds": sum(g["elapsed_seconds"] for g in entry["groups"] if g["split"] != "test"),
        }
        for size, entry in generation.items()
    }
    data = {
        "old": old,
        "new": new,
        "collection": collection,
        "generation": throughput,
        "benchmark": read_json(directory / "generation_benchmark.json"),
        "replays": replays,
        "status": manifest["status"],
        "dataset_fingerprint": manifest["semantic_fingerprint"],
    }
    write_json(
        directory / "development_quality.json", {k: v for k, v in data.items() if k != "replays"}
    )
    path = directory / "dataset_quality_report.html"
    render_quality(path, data)
    return path


HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PuzzlePilot AI | Dataset quality</title>
<style>
:root{color-scheme:dark;--bg:#10151c;--panel:#182331;--edge:#35475b;--ink:#edf5fb;
--muted:#a8bbce;--new:#69ddd1;--old:#90a8fa;--bad:#ffae8f}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 "Segoe UI",system-ui,sans-serif} main{max-width:1310px;margin:auto;padding:32px}
h1,h2,h3,p{margin:0} h1{font-size:clamp(27px,4vw,43px);letter-spacing:-.04em}
h2{font-size:23px} h3{font-size:16px}
section{margin-top:26px} .muted,small{color:var(--muted)} .muted{margin-top:5px}
.cards,.grid,.replay{display:grid;gap:12px;margin-top:12px}
.cards{grid-template-columns:repeat(auto-fit,minmax(143px,1fr))}
.grid{grid-template-columns:repeat(2,minmax(0,1fr))}
.replay{grid-template-columns:minmax(0,1.1fr) minmax(240px,1fr);align-items:start}
.panel,.card{min-width:0;border:1px solid var(--edge);background:var(--panel);
border-radius:12px;padding:14px}.card small{display:block}
.card strong{font-size:24px;color:var(--new)}
.controls{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin-top:10px}
select,button{background:#233247;border:1px solid var(--edge);border-radius:6px;padding:6px 9px;
color:var(--ink);font:inherit;max-width:100%}button:disabled{opacity:.5}
:focus-visible{outline:2px solid var(--new);outline-offset:2px}
.table{overflow:auto;margin-top:10px} table{border-collapse:collapse;white-space:nowrap;width:100%;
font-variant-numeric:tabular-nums} td,th{text-align:right;padding:6px 8px;
border-bottom:1px solid var(--edge)} td:first-child,th:first-child{text-align:left}
th{color:var(--muted);font-size:13px} tr:last-child td{border:0}
svg{display:block;width:100%;height:auto} #board{max-width:530px;margin:auto}
svg text{fill:var(--ink);font:12px "Segoe UI",system-ui,sans-serif}
.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:13px}
.legend span::before{content:"";display:inline-block;width:9px;height:9px;border-radius:50%;
background:var(--dot);margin-right:5px} .chart-status{min-height:24px;color:var(--muted)}
dl{display:grid;grid-template-columns:auto 1fr;gap:7px 12px} dt{color:var(--muted)}
dd{margin:0} #decision{color:var(--new)} #decision.error{color:var(--bad)}
@media(max-width:780px){main{padding:20px}.grid,.replay{grid-template-columns:1fr}}
@media(max-width:430px){main{padding:12px}.panel,.card{padding:10px}}
</style></head>
<body><main>
<header><h1>Fine-tuning dataset quality</h1>
<p class="muted" id="summary"></p></header>
<div id="cards" class="cards"></div>
<section><h2>Development distribution</h2>
<div class="grid">
<div class="panel"><label>Distribution
<select id="metric">
<option value="singleton_counts">Singleton regions</option>
<option value="depths">Placement depth</option>
<option value="legal_counts">Legal action count</option>
<option value="correct_counts">Correct action count</option>
<option value="region_sizes">Region size</option>
<option value="solver_nodes">Solver search nodes</option>
<option value="solver_backtracks">Solver backtracks</option>
</select></label>
<div class="legend"><span style="--dot:var(--old)">v0.1</span>
<span style="--dot:var(--new)">v1.0</span></div>
<svg id="hist" viewBox="0 0 580 165" role="img" aria-label="Old and new proportions"></svg>
<p id="chart-status" class="chart-status" aria-live="polite"></p></div>
<div class="panel" id="contrast"></div>
</div>
<div class="panel table" id="sizes"></div>
<div class="panel table" id="mixture"></div>
<div class="panel table" id="challenge"></div>
</section>
<section><h2>Generation strategy benchmark</h2>
<div class="controls"><label>Size <select id="benchmark-size"></select></label></div>
<div class="panel table" id="benchmark"></div>
<p class="muted">Candidate summaries include all geometrically valid candidates.
Accepted summaries include solver-verified, distinct puzzles.</p>
</section>
<section><h2>Expert-corrected collection</h2>
<div class="panel table" id="collection-totals"></div>
<div class="grid"><div class="panel table" id="rates"></div>
<div class="panel table" id="depth-rates"></div></div>
<div class="controls">
<label>Size <select id="size"><option value="">All</option></select></label>
<label>Mode <select id="mode"><option value="">All</option></select></label>
<label>Singletons <select id="singletons"><option value="">All</option></select></label>
<label>Intervention <select id="intervention"><option value="">Any</option>
<option value="yes">Occurred</option><option value="no">None</option></select></label>
<label>Training puzzle <select id="puzzle"></select></label>
</div>
<div class="replay">
<div class="panel"><svg id="board" viewBox="0 0 420 420" role="img"
aria-label="Training puzzle and recorded proposal"></svg></div>
<div class="panel"><h3 id="replay-heading"></h3>
<div class="controls"><button id="prev">Previous</button><button id="next">Next</button>
<button id="reset">Reset</button></div>
<dl id="details" aria-live="polite"></dl><p id="decision"></p>
<p class="muted">Dashed outline marks the model proposal during an intervention.
Solid outline marks the placement applied to the board.</p></div>
</div></section></main>
<script id="data" type="application/json">__QUALITY_DATA__</script>
<script>
"use strict";
const get=id=>document.getElementById(id);
const data=JSON.parse(get("data").textContent);
const {old, new:current, collection, benchmark, replays, generation}=data;
const a=old.overall,b=current.overall;
const num=x=>x==null?"—":x.toLocaleString("en-US");
const pct=x=>x==null?"—":(100*x).toFixed(2)+"%";
const fixed=x=>x==null?"—":x.toFixed(2);
const add=(p,tag,t)=>{
  const el=document.createElement(tag);if(t!==undefined)el.textContent=t;p.append(el);return el;
};
const svg=(p,tag,attrs,t)=>{
  const el=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
  if(t!==undefined)el.textContent=t;p.append(el);return el;
};
get("summary").textContent="v0.1 and v1.0 train and validation · "+data.status+" v1.0 inventory";
for(const [label,value] of [
  ["Development puzzles",num(b.puzzles)],["Development states",num(b.states)],
  ["Training states",num(collection.distinct_final)],
  ["Interventions",num(collection.interventions)],
  ["Intervention rate",pct(collection.intervention_rate)],
  ["Deduplicated overlap",num(collection.overlap)]
]){
  const card=add(get("cards"),"div");card.className="card";
  add(card,"small",label);add(card,"strong",value);
}
function table(id,heads,rows){
  const parent=get(id);parent.replaceChildren();
  const t=add(parent,"table"), head=add(add(t,"thead"),"tr"), body=add(t,"tbody");
  heads.forEach(v=>add(head,"th",v).scope="col");
  for(const row of rows){
    const tr=add(body,"tr");
    for(const value of row)add(tr,"td",value);
  }
}
table("contrast",["Measure","v0.1","v1.0"],[
  ["Zero singleton regions",pct(a.zero_singleton_fraction),pct(b.zero_singleton_fraction)],
  ["At most one singleton",pct(a.at_most_one_singleton_fraction),
    pct(b.at_most_one_singleton_fraction)],
  ["Over half singleton regions",pct(a.over_half_singleton_fraction),
    pct(b.over_half_singleton_fraction)],
  ["Mean singleton count",fixed(a.mean_singletons),fixed(b.mean_singletons)],
  ["Forced move available",pct(a.forced_prevalence),pct(b.forced_prevalence)],
  ["States without forced moves",num(a.no_forced_states),num(b.no_forced_states)],
  ["States without singleton moves",num(a.no_singleton_states),num(b.no_singleton_states)]
]);
table("sizes",["Size","Old puzzles","New puzzles","Old mean singletons","New mean singletons",
  "New forced moves","Development puzzles / s"],Object.entries(current.by_size).map(([key,value])=>{
  const g=generation[key],prior=old.by_size[key];
  return [key+" × "+key,num(prior.puzzles),num(value.puzzles),fixed(prior.mean_singletons),
    fixed(value.mean_singletons),pct(value.forced_prevalence),g.seconds?fixed(g.puzzles/g.seconds):"—"];
}));
table("mixture",["Generation mode","Training puzzles","Validation puzzles"],
  Object.keys(b.modes).map(mode=>[mode,num(current.by_split.train.modes[mode]||0),
    num(current.by_split.validation.modes[mode]||0)]));
const challengeNames={
  zero_singleton_board:"Zero-singleton boards",at_most_one_singleton_board:"At most one singleton",
  no_singleton_move:"No singleton move",no_forced_move:"No forced move",mixed_choice:"Mixed choice",
  intermediate_depth:"Intermediate depth",size_7_or_8:"7 × 7 and 8 × 8",
  high_search_cost:"High search cost"
};
table("challenge",["Validation subset","Puzzles","States"],
  Object.entries(current.challenge).map(([key,r])=>[challengeNames[key],r.puzzles,r.states]));
function drawHistogram(){
  const key=get("metric").value, chart=get("hist");chart.replaceChildren();
  const keys=[...new Set([...Object.keys(a[key]),...Object.keys(b[key])])].sort((x,y)=>Number(x)-y);
  const totals=[a,b].map(s=>Object.values(s[key]).reduce((n,v)=>n+v,0));
  const values=keys.map(k=>[a,b].map((s,j)=>(s[key][k]||0)/Math.max(1,totals[j])));
  const peak=Math.max(.001,...values.flat())*1.05;
  svg(chart,"line",{x1:30,x2:565,y1:136,y2:136,stroke:"#7991a8"});
  const width=535/Math.max(1,keys.length);
  for(const [i,k] of keys.entries()){
    const x=30+i*width;
    if(i%Math.ceil(keys.length/11)===0)
      svg(chart,"text",{x:x+width/2,y:154,"text-anchor":"middle"},k);
    const group=svg(chart,"g",{tabindex:0});
    const title=k+" · v0.1 "+pct(values[i][0])+" · v1.0 "+pct(values[i][1]);
    svg(group,"title",{},title);
    for(let j=0;j<2;j++){
      const height=118*values[i][j]/peak;
      svg(group,"rect",{x:x+j*width/2,y:136-height,width:Math.max(1,width/2-1),height,
        fill:j?"#69ddd1":"#90a8fa"});
    }
    for(const e of ["focus","pointerenter"])group.addEventListener(e,()=>{
      get("chart-status").textContent=title;
    });
  }
  get("chart-status").textContent="Share within each development dataset";
}
get("metric").addEventListener("change",drawHistogram);drawHistogram();
function options(id,values){
  for(const value of values)add(get(id),"option",value).value=value;
}
options("benchmark-size",[...new Set(benchmark.rows.map(r=>r.size))]);
function compare(){
  const size=Number(get("benchmark-size").value);
  table("benchmark",["Mode","Candidates","Accepted","Yield","Duplicates","Puzzles/s",
    "Candidate singleton mean","Accepted singleton mean","Accepted region SD","Median nodes",
    "Median backtracks"],benchmark.rows.filter(r=>r.size===size).map(r=>[
    r.strategy,r.candidates,r.accepted,pct(r.acceptance_rate),pct(r.duplicate_rate),
    fixed(r.accepted_per_second),fixed(r.candidate_layouts.mean_singletons),
    fixed(r.accepted_layouts.mean_singletons),fixed(r.accepted_layouts.mean_region_size_sd),
    num(r.median_uniqueness_nodes),num(r.median_uniqueness_backtracks)
  ]));
}
get("benchmark-size").addEventListener("change",compare);compare();
table("collection-totals",["State provenance","Count"],[
  ["Stratified",num(collection.stratified)],["Policy collected",num(collection.policy)],
  ["Both methods",num(collection.overlap)],["Distinct training",num(collection.distinct_final)]
]);
for(const [target,rows,label] of [["rates",collection.by_size,"Board size"],
  ["depth-rates",collection.by_depth,"Queens placed"]]){
  table(target,[label,"Policy states","Interventions","Rate"],
    Object.entries(rows).map(([key,r])=>[key,num(r.steps),num(r.interventions),pct(r.rate)]));
}
const colors=["#38678d","#70517d","#327066","#80553e","#803e62","#435997","#716330","#376b78"];
options("size",[...new Set(replays.map(r=>r.size))].sort((x,y)=>x-y));
options("mode",[...new Set(replays.map(r=>r.mode))].sort());
options("singletons",[...new Set(replays.map(r=>r.singletons))].sort((x,y)=>x-y));
const puzzles=new Map(replays.map(r=>[String(r.index),r]));
let active=null,step=0;
function filter(){
  const select=get("puzzle"), prior=select.value, intervention=get("intervention").value;
  select.replaceChildren();
  for(const puzzle of replays){
    if(["size","mode","singletons"].some(id=>get(id).value&&
        get(id).value!==String(puzzle[id])))continue;
    if(intervention&&(intervention==="yes")!==(puzzle.interventions>0))continue;
    add(select,"option","Puzzle "+(puzzle.index+1)+" · "+puzzle.mode+" · "+
      puzzle.interventions+" interventions").value=puzzle.index;
  }
  if([...select.options].some(o=>o.value===prior))select.value=prior;
  selectPuzzle();
}
function cell(action,n){
  return action==null?"—":"R"+(Math.floor(action/n)+1)+" C"+(action%n+1)+" · ID "+action;
}
function selectPuzzle(){
  active=puzzles.get(get("puzzle").value)||null;step=0;draw();
}
function draw(){
  const board=get("board"),details=get("details");
  board.replaceChildren();details.replaceChildren();
  get("prev").disabled=!active||step===0;
  get("next").disabled=!active||step===active.steps.length;
  get("reset").disabled=!active||step===0;
  if(!active){
    get("replay-heading").textContent="No matching training puzzles";
    get("decision").textContent="";
    return;
  }
  const t=active,n=t.size,w=392/n,complete=step===t.steps.length;
  const last=t.steps[t.steps.length-1];
  const s=complete?{placed:[...last.placed,last.applied_action],depth:n}:t.steps[step];
  get("replay-heading").textContent=n+" × "+n+" · "+t.mode+" · "+t.singletons+" singleton regions";
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    const id=r*n+c,x=14+c*w,y=14+r*w,region=t.regions[r][c];
    svg(board,"rect",{x,y,width:w,height:w,fill:colors[region%colors.length],
      stroke:"#a5b2c7","stroke-opacity":.3,"data-cell":id});
    if(s.placed.includes(id)){
      const crown=svg(board,"g",{transform:"translate("+(x+.24*w)+" "+(y+.24*w)+
        ") scale("+w/46+")",class:"queen"});
      svg(crown,"path",{d:"M1 3 L7 8 L12 1 L17 8 L23 3 L20 16 L4 16 Z M4 20 H20",
        stroke:"#111827",fill:"#edf5fb","stroke-width":1.4});
    }
    if(s.proposal===id&&s.intervention){
      svg(board,"rect",{x:x+4,y:y+4,width:w-8,height:w-8,fill:"none",stroke:"#ffae8f",
        "stroke-width":3,"stroke-dasharray":"5 3",class:"proposal"});
    }
    if(s.applied_action===id){
      svg(board,"rect",{x:x+3,y:y+3,width:w-6,height:w-6,fill:"none",stroke:"#69ddd1",
        "stroke-width":3,class:"applied"});
    }
    if(c>0&&t.regions[r][c-1]!==region)
      svg(board,"line",{x1:x,x2:x,y1:y,y2:y+w,stroke:"#ecf4fe","stroke-width":2});
    if(r>0&&t.regions[r-1][c]!==region)
      svg(board,"line",{x1:x,x2:x+w,y1:y,y2:y,stroke:"#ecf4fe","stroke-width":2});
  }
  for(const [name,value] of [
    ["Step",complete?"Solved":(step+1)+" / "+t.steps.length],["Queens placed",s.depth],
    ["Model proposal",cell(s.proposal,n)],["Proposal probability",pct(s.probability)],
    ["Expert correction",cell(s.expert_correction,n)],
    ["Applied placement",cell(s.applied_action,n)],
    ["Sampling provenance",s.sources?.join(", ")||"—"]
  ]){add(details,"dt",name);add(details,"dd",value);}
  const decision=get("decision");
  decision.textContent=complete?"Recorded placements completed the puzzle.":
    s.intervention?"Expert intervention applied.":"Model proposal accepted.";
  decision.className=s.intervention?"error":"";
}
for(const id of ["size","mode","singletons","intervention"]){
  get(id).addEventListener("change",filter);
}
get("puzzle").addEventListener("change",selectPuzzle);
get("prev").addEventListener("click",()=>{step--;draw();});
get("next").addEventListener("click",()=>{step++;draw();});
get("reset").addEventListener("click",()=>{step=0;draw();});
filter();
</script></body></html>
"""

"""Build and cross-check the portable fine-tuning comparison dashboard."""

import csv
import json
from pathlib import Path

from puzzle_pilot.data.storage import read_json

from .fine_tuning_source import identity_digest
from .run_files import atomic_text


def check_report(directory: Path, protocol: dict, comparison: dict, replays: dict) -> None:
    """Verify chart and replay values against committed histories and paired outcomes."""
    if comparison["protocol_sha256"] != identity_digest(protocol):
        raise ValueError("The report comparison belongs to a different frozen protocol")
    for arm, entry in comparison["arms"].items():
        name = f"v2_{arm}_seed{protocol['seed']}"
        history = entry["history"]
        logged = [
            json.loads(line)
            for line in (directory / name / "metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        with (directory / name / "history.csv").open(encoding="utf-8", newline="") as stream:
            csv_rows = list(csv.DictReader(stream))
        if history != logged or len(csv_rows) != len(history):
            raise ValueError("Comparison history differs from committed arm logs")
        for csv_row, row in zip(csv_rows, history, strict=True):
            v = row["validation"]
            if (
                int(csv_row["step"]) != row["step"]
                or int(csv_row["validation_solved"]) != v["rollout"]["solved"]
                or float(csv_row["validation_kl_divergence"]) != v["states"]["all"]["kl_divergence"]
            ):
                raise ValueError("Comparison chart data differs from CSV history")
    primary = comparison["paired"]["b_minus_a"]["solve"]
    if replays.keys() != primary["pairs"].keys():
        raise ValueError("Replay identities and matched outcomes differ")
    for key, puzzle in replays.items():
        a, b = (float(puzzle["paths"][arm]["status"] == "SOLVED") for arm in ("a", "b"))
        if (b, a) != (primary["pairs"][key]["primary"], primary["pairs"][key]["comparison"]):
            raise ValueError("Replay terminal outcome differs from the primary comparison")
    for arm in ("v1", "a", "b"):
        record = (
            comparison["baseline"]
            if arm == "v1"
            else (comparison["arms"][arm]["checkpoints"]["last"]["metrics"])
        )
        count = sum(r["paths"][arm]["status"] == "SOLVED" for r in replays.values())
        if record["rollout"]["solved"] != count or record["rollout"]["puzzles"] != len(replays):
            raise ValueError("Replay solved counts disagree with the recorded checkpoint")


def generate_report(directory: Path) -> Path:
    """Render the report from recorded arrays and outcomes without running inference."""
    protocol = read_json(directory / "protocol.json")
    comparison = read_json(directory / "comparison.json")
    replays = read_json(directory / "validation_replays.json")
    check_report(directory, protocol, comparison, replays)
    output = directory / "fine_tuning_comparison.html"
    data = json.dumps(
        {"protocol": protocol, "comparison": comparison, "replays": replays}, allow_nan=False
    ).replace("<", "\\u003c")
    atomic_text(output, HTML.replace("__FINETUNE_DATA__", data))
    return output


HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PuzzlePilot AI | Fine-tuning comparison</title>
<style>
:root{color-scheme:dark;--bg:#10151e;--panel:#192332;--border:#34475f;--text:#edf4fd;
--muted:#afc1d4;--v1:#bdabf7;--a:#8ab4ff;--b:#65ddc6;--bad:#ffab92}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:1400px;margin:auto;padding:35px}h1,h2,h3,p{margin:0}
h1{font-size:clamp(28px,4.5vw,46px);letter-spacing:-.04em;line-height:1.15}
h2{font-size:24px;letter-spacing:-.02em}h3{font-size:17px}section{margin-top:26px}
.muted,small{color:var(--muted)}.muted{margin-top:7px}.grid,.cards,.replays{display:grid;
gap:13px;margin-top:12px}
.cards{grid-template-columns:repeat(auto-fit,minmax(145px,1fr))}
.grid{grid-template-columns:repeat(2,minmax(0,1fr))}
.replays{grid-template-columns:repeat(3,minmax(0,1fr))}
.panel,.card{min-width:0;background:var(--panel);border:1px solid var(--border);
border-radius:12px;padding:15px}.card small{display:block}.card strong{font-size:22px}
.controls,.legend{display:flex;flex-wrap:wrap;align-items:center;gap:9px;margin-top:9px}
.controls button,.controls select{font:inherit;border-radius:6px;padding:6px 9px;
color:var(--text);background:#24354b;border:1px solid var(--border);max-width:100%}
button:disabled{opacity:.48} :focus-visible{outline:2px solid var(--b);outline-offset:2px}
svg{display:block;width:100%;height:auto}svg text{fill:var(--muted);font:11px system-ui}
.legend{color:var(--muted);font-size:12px}.key::before{content:"";display:inline-block;
width:9px;height:9px;border-radius:50%;background:var(--key);margin-right:6px}
.detail{color:var(--muted);font-size:13px;margin-top:7px;min-height:36px}
.table{overflow-x:auto;margin-top:12px}table{border-collapse:collapse;width:100%;
white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:8px;text-align:right;
border-bottom:1px solid var(--border)}th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-size:13px}tr:last-child td{border-bottom:none}
.bar{display:grid;grid-template-columns:minmax(115px,1fr) minmax(80px,1.2fr);
gap:10px;align-items:center;margin:8px 0}.tracks{display:grid;gap:4px}
.track{height:8px;border-radius:8px;background:#2a3b53}.fill{height:100%;border-radius:8px}
.board-card svg{max-width:350px;margin:auto}.replay-label{min-height:45px;color:var(--muted)}
.replay-label.error{color:var(--bad)}
@media(max-width:825px){main{padding:19px}.grid{grid-template-columns:1fr}}
@media(max-width:590px){main{padding:13px}.replays{grid-template-columns:1fr}}
</style></head><body><main>
<header><h1>Matched fine-tuning comparison</h1><p class="muted" id="protocol"></p></header>
<div class="cards" id="stats"></div>
<section><h2>Validation results</h2><div class="panel table" id="final"></div>
<div class="panel table" id="best"></div><div class="panel table" id="pairs"></div>
<div class="panel table" id="puzzle-challenges"></div>
<div class="panel table" id="heuristics"></div>
<p class="muted">Paired intervals resample whole puzzles by size. The experiment used one
training seed. Results describe this run and this validation distribution.</p>
</section>
<section><h2>Learning and evaluation</h2><div class="panel table" id="exposure"></div>
<div class="grid" id="charts"></div></section>
<section><h2>Validation puzzle replay</h2>
<div class="controls">
<label>Outcome <select id="filter">
<option value="all">All validation puzzles</option>
<option value="improved">V1 failed, fine-tuning solved</option>
<option value="regressed">V1 solved, fine-tuning failed</option>
<option value="a_win">V2-A solved, V2-B failed</option>
<option value="b_win">V2-B solved, V2-A failed</option>
<option value="all_failed">All models failed</option>
</select></label>
<label>Puzzle <select id="puzzle"></select></label>
<button id="prev">Previous</button><button id="next">Next</button><button id="reset">Reset</button>
</div>
<p id="step" aria-live="polite" class="muted"></p>
<div id="replays" class="replays"></div>
</section></main>
<script id="data" type="application/json">__FINETUNE_DATA__</script>
<script>
"use strict";
const get = id => document.getElementById(id);
const {protocol:p,comparison:c,replays} = JSON.parse(get("data").textContent);
const labels = {v1:"Frozen V1",a:"V2-A · Stratified",b:"V2-B · Combined"};
const colors = {v1:"#bdabf7",a:"#8ab4ff",b:"#65ddc6"};
const pct = x => x == null ? "—" : (100*x).toFixed(2)+"%";
const pp = x => (x>0?"+":"")+(100*x).toFixed(2)+" pp";
const num = x => x == null ? "—" : x.toLocaleString("en-US");
const val = x => x == null ? "—" : x.toFixed(4);
const add = (parent,tag,txt) => {
  const n=document.createElement(tag);
  if(txt!==undefined)n.textContent=txt;
  parent.append(n);return n;
};
const svg = (parent,tag,attrs,txt) => {
  const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
  if(txt!==undefined)n.textContent=txt;
  parent.append(n);return n;
};
const arms = ["a","b"], models = ["v1","a","b"];
const finals = {v1:c.baseline,...Object.fromEntries(arms.map(arm=>[
  arm,c.arms[arm].checkpoints.last.metrics]))};
const primary = c.paired.b_minus_a.solve, training = p.arms.a.training;
get("protocol").textContent="v1.0 validation · "+num(p.pretrained.parameters)+" parameters · "+
  "Full-network FP32 AdamW · Batch "+training.batch_size+" · LR "+training.learning_rate+
  " · Weight decay "+training.weight_decay+" · L2 clip "+training.max_gradient_norm+
  " · Seed "+p.seed;
for(const [name,value] of [
  ["Updates per arm",num(p.arms.a.updates)],
  ["Presentations per arm",num(c.arms.a.summary.exposure.presentations)],
  ["V2-B minus V2-A",pp(primary.estimate)],
  ["95% paired interval",primary.ci95.map(pp).join(" to ")],
  ["Training seconds A / B",arms.map(a=>c.arms[a].summary.seconds.toFixed(1)).join(" / ")],
  ["Peak allocated MiB A / B",
    arms.map(a=>c.arms[a].summary.peak_allocated_mib.toFixed(2)).join(" / ")]
]){
  const card=add(get("stats"),"div");card.className="card";
  add(card,"small",name);add(card,"strong",value);
}
function table(id,heads,rows){
  const t=add(get(id),"table"),h=add(add(t,"thead"),"tr"),b=add(t,"tbody");
  heads.forEach(x=>add(h,"th",x).scope="col");
  rows.forEach(row=>{const tr=add(b,"tr");row.forEach(x=>add(tr,"td",x));});
}
function metricRow(m){
  return [m.rollout.solved+"/"+m.rollout.puzzles,pct(m.rollout.solve_rate),
    pct(m.states.all.top1_accuracy),val(m.states.all.kl_divergence),pct(m.states.all.correct_mass)];
}
const finalColumns=["Matched budget","Eligible states","Solved","Solve rate","Top-1","KL",
  "Correct mass"];
table("final",finalColumns,
  models.map(key=>[labels[key],key==="v1"?"—":num(Object.values(p.eligible_by_size[key])
    .reduce((a,b)=>a+b,0)),...metricRow(finals[key])]));
table("best",["Checkpoint","Update","Solved","Solve rate","Top-1","KL","Correct mass"],
  arms.flatMap(key=>["best_solve","best_kl"].map(role=>{
    const selected=c.arms[key].checkpoints[role];
    return [labels[key]+" · "+(role==="best_solve"?"Best solve":"Best KL"),selected.step,
      ...metricRow(selected.metrics)];
  })));
const pairLabels={b_minus_a:"Final B versus A",a_minus_v1:"Final A versus V1",
  b_minus_v1:"Final B versus V1",best_solve_b_minus_a:"Best solve B versus A",
  best_kl_b_minus_a:"Best KL B versus A"};
table("pairs",["Paired comparison","Solve difference","95% interval","Wins","Losses","Ties"],
  Object.entries(c.paired).map(([key,{solve:s}])=>[pairLabels[key],pp(s.estimate),
    s.ci95.map(pp).join(" to "),s.primary_favored,s.comparison_favored,s.equal]));
const puzzleGroups={zero_singleton_board:"Zero-singleton boards",
  at_most_one_singleton_board:"At most one singleton",size_7_or_8:"Sizes 7 and 8",
  high_search_cost:"High search cost"};
table("puzzle-challenges",["Validation puzzle group","Puzzles",...models.map(k=>labels[k])],
  Object.entries(puzzleGroups).map(([key,label])=>[label,finals.v1.rollout_challenges[key].puzzles,
    ...models.map(k=>pct(finals[k].rollout_challenges[key].solve_rate))]));
const heur={random:"Uniform legal",first:"First legal",singleton:"Singleton-first",
  forced:"Forced-move-first"};
table("heuristics",["Observable baseline","Validation top-1","Validation solve rate","Episodes"],
  Object.entries(c.heuristic_rollouts).map(([key,r])=>[heur[key],
    pct(c.heuristic_actions[key].overall.accuracy),pct(r.overall.solve_rate),r.overall.episodes]));
table("exposure",["Arm","Presentations","Unique states","Unique puzzles","Repeated presentations",
  "Intervention presentations","Peak reserved MiB"],arms.map(key=>{
    const summary=c.arms[key].summary, e=summary.exposure;
    return [labels[key],num(e.presentations),num(e.unique_states),num(e.unique_puzzles),
      num(e.repeated_presentations),num(e.intervention_presentations),
      summary.peak_reserved_mib.toFixed(2)];
  }));
function panel(title, keys=models){
  const box=add(get("charts"),"article");box.className="panel";
  add(box,"h3",title);
  const legend=add(box,"div");legend.className="legend";
  for(const key of keys){
    const k=add(legend,"span",labels[key]);k.className="key";
    k.style.setProperty("--key",colors[key]);
  }
  return box;
}
function curves(title, series, format){
  const box=panel(title, []);
  const legend=box.children[1];
  const chart=svg(box,"svg",{viewBox:"0 0 560 180",role:"img","aria-label":title});
  const detail=add(box,"p");detail.className="detail";detail.setAttribute("aria-live","polite");
  const maximum=Math.max(.001,...series.flatMap(s=>s.points.map(([,y])=>y)))*1.07;
  const top=format===pct?Math.min(1,maximum):maximum;
  const x=step=>55+step/(p.arms.a.updates)*489, y=value=>145-value/top*124;
  for(let i=0;i<=4;i++){
    const value=top*i/4, yy=y(value);
    svg(chart,"line",{x1:55,x2:544,y1:yy,y2:yy,stroke:"#34475f"});
    svg(chart,"text",{x:49,y:yy+4,"text-anchor":"end"},format(value));
  }
  for(let i=0;i<=3;i++){
    const step=p.arms.a.updates*i/3;
    svg(chart,"text",{x:x(step),y:169,"text-anchor":"middle"},num(step));
  }
  for(const s of series){
    const k=add(legend,"span",s.label);k.className="key";k.style.setProperty("--key",colors[s.key]);
    svg(chart,"polyline",{points:s.points.map(([step,v])=>x(step)+","+y(v)).join(" "),
      fill:"none",stroke:colors[s.key],"stroke-width":2,"stroke-dasharray":s.dash||""});
    for(const [step,v] of s.points){
      const dot=svg(chart,"circle",{cx:x(step),cy:y(v),r:4,tabindex:0,fill:colors[s.key]});
      const title=s.label+" · Update "+num(step)+" · "+format(v);
      svg(dot,"title",{},title);
      for(const event of ["focus","pointerenter"])dot.addEventListener(event,()=>{
        detail.textContent=title;
      });
    }
  }
  detail.textContent="Optimizer updates · Focus or hover a point for its value.";
}
function curveSeries(f, train=false){
  const series=arms.map(key=>({key,label:labels[key]+(train?" · Training":" · Validation"),
    dash:train?"5 3":"",
    points:c.arms[key].history.map(r=>[r.step,f(r)]).filter(([,v])=>v!=null)}));
  if(!train){
    const value=f({validation:c.baseline});
    series.unshift({key:"v1",label:labels.v1,dash:"4 4",
      points:[[0,value],[p.arms.a.updates,value]]});
  }
  return series;
}
function bars(title, keys, rows, format){
  const box=panel(title,keys);
  const max=Math.max(.001,...rows.flatMap(([,values])=>values.filter(v=>v!=null)));
  const detail=add(box,"p");detail.className="detail";detail.setAttribute("aria-live","polite");
  for(const [name,values] of rows){
    const row=add(box,"div");row.className="bar";row.tabIndex=0;
    add(row,"span",name);
    const tracks=add(row,"div");tracks.className="tracks";
    values.forEach((v,i)=>{
      const track=add(tracks,"div");track.className="track";
      const fill=add(track,"div");fill.className="fill";fill.style.width=100*(v||0)/max+"%";
      fill.style.background=colors[keys[i]];track.title=labels[keys[i]]+" · "+format(v);
    });
    for(const event of ["focus","pointerenter"])row.addEventListener(event,()=>{
      detail.textContent=name+" · "+values.map((v,i)=>labels[keys[i]]+" "+format(v)).join(" · ");
    });
  }
}
curves("Validation solve rate",curveSeries(r=>r.validation.rollout.solve_rate),pct);
curves("Validation KL divergence",curveSeries(r=>r.validation.states.all.kl_divergence),val);
curves("Training and validation cross-entropy",[
  ...curveSeries(r=>r.validation.states.all.cross_entropy),
  ...curveSeries(r=>r.training?.metrics.cross_entropy,true)],val);
curves("Validation correct probability mass",
  curveSeries(r=>r.validation.states.all.correct_mass),pct);
bars("Solve rate by board size",models,Object.keys(finals.v1.rollout_by_size).map(size=>[
  size+" × "+size,models.map(k=>finals[k].rollout_by_size[size].solve_rate)
]),pct);
const groups = {zero_singleton_board:"Zero-singleton boards",
  at_most_one_singleton_board:"≤1 singleton",
  no_singleton_move:"No singleton move",no_forced_move:"No forced move",mixed_choice:"Mixed choice",
  intermediate_depth:"Intermediate depth",size_7_or_8:"Sizes 7 and 8",
  high_search_cost:"High search cost"};
bars("Challenging state accuracy",models,Object.entries(groups).map(([key,label])=>[
  label+" ("+num(finals.v1.states[key].samples)+")",
  models.map(k=>finals[k].states[key].top1_accuracy)
]),pct);
curves("Gradient clipping frequency",curveSeries(r=>r.training?.clipping_frequency,true),pct);
bars("Relative parameter change",arms,Object.keys(c.arms.a.checkpoints.parameter_changes).map(key=>[
  key,arms.map(a=>c.arms[a].checkpoints.parameter_changes[key].relative_change)
]),pct);
bars("Presentations by provenance",arms,[
  ["Stratified","stratified_presentations"],["Policy","policy_presentations"],
  ["Shared","shared_presentations"],["Intervention","intervention_presentations"],
  ["Repeated","repeated_presentations"]
].map(([label,key])=>[label,arms.map(a=>c.arms[a].summary.exposure[key])]),num);
bars("Legacy v0.1 validation",models,[
  ["Top-1 accuracy",models.map(k=>c.legacy[k].states.all.top1_accuracy)],
  ["Solve rate",models.map(k=>c.legacy[k].rollout.solve_rate)],
  ["Correct mass",models.map(k=>c.legacy[k].states.all.correct_mass)]
],pct);

const select=get("puzzle"), options=Object.entries(replays);
const filters={
  all:()=>true, improved:([v,a,b])=>!v&&(a||b), regressed:([v,a,b])=>v&&(!a||!b),
  a_win:([,a,b])=>a&&!b,b_win:([,a,b])=>b&&!a,all_failed:([v,a,b])=>!v&&!a&&!b,
};
const palette=["#385f84","#694875","#306760","#80563e","#843c67","#424f92","#726935","#396978"];
let current=null, step=0;
const boards={};
for(const key of models){
  const box=add(get("replays"),"article");box.className="panel board-card";
  add(box,"h3",labels[key]);
  const board=svg(box,"svg",{viewBox:"0 0 320 320",role:"img","aria-label":labels[key]+" replay"});
  const status=add(box,"p");status.className="replay-label";
  boards[key]={board,status};
}
function filter(){
  const previous=select.value;select.replaceChildren();
  options.forEach(([key,puzzle],i)=>{
    const outcome=models.map(m=>puzzle.paths[m].status==="SOLVED");
    if(filters[get("filter").value](outcome))
      add(select,"option","Puzzle "+(i+1)+" · "+puzzle.size+"×"+puzzle.size).value=key;
  });
  if([...select.options].some(option=>option.value===previous))select.value=previous;
  choose();
}
function choose(){
  current=replays[select.value]||null;step=0;draw();
}
function draw(){
  const end=current?Math.max(...models.map(k=>current.paths[k].actions.length)):0;
  get("prev").disabled=!current||!step;
  get("next").disabled=!current||step>=end;
  get("reset").disabled=!current||!step;
  get("step").textContent=current?"Step "+step+" of "+end+" · "+select.value.slice(0,12):
    "No puzzles match this outcome.";
  for(const key of models){
    const {board,status}=boards[key];board.replaceChildren();
    if(!current){status.textContent="";continue;}
    const t=current, path=t.paths[key], n=t.size, w=296/n;
    const placed=new Set(path.actions.slice(0,step)), proposed=path.actions[step];
    const wrong=path.first_error_depth!=null&&step>=path.first_error_depth;
    const firstWrong=path.actions[path.first_error_depth];
    for(let row=0;row<n;row++)for(let col=0;col<n;col++){
      const i=row*n+col,x=12+col*w,y=12+row*w,region=t.regions[row][col];
      svg(board,"rect",{x,y,width:w,height:w,fill:palette[region%palette.length],
        stroke:"#a6b6ca","stroke-opacity":.38,"data-cell":i});
      if(placed.has(i)){
        const mark=svg(board,"g",{transform:"translate("+(x+.25*w)+" "+(y+.25*w)+
          ") scale("+w/45+")",class:"queen"});
        svg(mark,"path",{d:"M1 3 L7 8 L12 1 L17 8 L23 3 L20 16 L4 16 Z M4 20 H20",
          fill:"#f7fcff",stroke:"#142033","stroke-width":1.5});
      }
      if(i===proposed||(wrong&&firstWrong===i))svg(board,"rect",{
        x:x+3,y:y+3,width:w-6,height:w-6,rx:3,fill:"none","stroke-width":3,
        stroke:wrong&&i===firstWrong?"#ffab92":"#65ddc6",
        class:wrong&&i===firstWrong?"first-error":"prediction"});
      if(col&&t.regions[row][col-1]!==region)
        svg(board,"line",{x1:x,x2:x,y1:y,y2:y+w,stroke:"#e6f1fb","stroke-width":2});
      if(row&&t.regions[row-1][col]!==region)
        svg(board,"line",{x1:x,x2:x+w,y1:y,y2:y,stroke:"#e6f1fb","stroke-width":2});
    }
    const choice=proposed===undefined?path.status.replaceAll("_"," ").toLowerCase():
      "Next placement R"+(Math.floor(proposed/n)+1)+" C"+(proposed%n+1)+" · ID "+proposed;
    status.textContent=choice+(wrong?" · First incorrect placement at depth "+
      path.first_error_depth:"");
    status.className="replay-label"+(wrong?" error":"");
  }
}
get("filter").addEventListener("change",filter);select.addEventListener("change",choose);
get("next").addEventListener("click",()=>{step++;draw();});
get("prev").addEventListener("click",()=>{step--;draw();});
get("reset").addEventListener("click",()=>{step=0;draw();});
filter();
</script></body></html>
"""

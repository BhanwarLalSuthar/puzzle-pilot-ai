"""Cross-check saved research evidence and render an offline interactive report."""

import json
from math import isclose
from pathlib import Path

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json

from .fine_tuning_source import identity_digest
from .research_analysis import choose_candidate
from .run_files import atomic_text


def check_evidence(protocol: dict, result: dict, outcomes: dict, candidate: dict) -> None:
    """Check paired puzzle evidence, seed endpoints, and the pinned candidate."""
    if result["protocol_sha256"] != identity_digest(protocol) or candidate != result["candidate"]:
        raise ValueError("Report and frozen protocol identities disagree")
    representative = protocol["selection"]["representative_seed"]
    chosen, evidence = choose_candidate(result["runs"], representative)
    if (chosen, evidence["checkpoint"]) != (candidate["condition"], candidate["checkpoint"]):
        raise ValueError("Report candidate differs from the predeclared selection rule")
    for arm, seeds in result["runs"].items():
        solves = []
        for seed, run in seeds.items():
            paths = outcomes[arm][seed]
            final = run["final"]["rollout"]
            total = sum(row["status"] == "SOLVED" for row in paths.values())
            if len(paths) != final["puzzles"] or total != final["solved"]:
                raise ValueError("Report solved counts disagree with recorded outcomes")
            if run["history"][-1]["validation"]["rollout"]["solved"] != total:
                raise ValueError("Final history entry disagrees with report endpoint")
            solves.append(total / len(paths))
        if not isclose(sum(solves) / len(solves), result["conditions"][arm]["mean_solve_rate"]):
            raise ValueError("Report solve mean differs from seed evidence")


def generate_report(directory: Path) -> Path:
    """Publish a self-contained comparison from recorded artifacts only."""
    protocol = read_json(directory / "protocol.json")
    result = read_json(directory / "research_comparison.json")
    candidate = read_json(directory / "candidate.json")
    check_evidence(protocol, result, read_json(directory / "validation_outcomes.json"), candidate)
    if (
        sha256_file(Path(candidate["checkpoint"]["path"]))
        != candidate["checkpoint"]["checkpoint_sha256"]
    ):
        raise ValueError("Selected checkpoint bytes differ from the recorded candidate")
    # The per-puzzle outcome rows remain machine-readable in the artifacts. The
    # dashboard embeds the reported intervals, means, and run histories.
    pairs = {
        name: {
            key: {k: v for k, v in values.items() if k != "puzzle_outcomes"}
            if isinstance(values, dict)
            else values
            for key, values in pair.items()
        }
        for name, pair in result["paired_comparisons"].items()
    }
    data = json.dumps(
        {"protocol": protocol, "result": result | {"paired_comparisons": pairs}},
        allow_nan=False,
    ).replace("<", "\\u003c")
    path = directory / "research_comparison.html"
    atomic_text(path, HTML.replace("__RESEARCH_DATA__", data))
    return path


HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PuzzlePilot AI | Multi-seed research</title>
<style>
:root{color-scheme:dark;--bg:#0e141e;--panel:#182333;--edge:#334760;--ink:#edf5ff;
--muted:#b4c6d9;--accent:#72dbc9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 "Segoe UI",system-ui,sans-serif}main{max-width:1440px;margin:auto;padding:36px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(28px,4vw,46px);letter-spacing:-.04em}
h2{font-size:23px}h3{font-size:17px}section{margin-top:26px}.muted,small{color:var(--muted)}
.muted{margin-top:6px}.cards,.grid{display:grid;gap:12px;margin-top:12px}
.cards{grid-template-columns:repeat(auto-fit,minmax(170px,1fr))}.grid{grid-template-columns:1fr 1fr}
.panel,.card{min-width:0;background:var(--panel);border:1px solid var(--edge);
border-radius:12px;padding:15px}.card small{display:block}.card strong{font-size:20px}
.table{overflow:auto;margin-top:10px}table{border-collapse:collapse;width:100%;
white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:7px 9px;text-align:right;
border-bottom:1px solid var(--edge)}td:first-child,th:first-child{text-align:left}
th{color:var(--muted);font-size:13px}tr:last-child td{border:0}.heat{border-radius:6px}
select{background:#24354d;color:var(--ink);border:1px solid var(--edge);padding:5px 8px;
border-radius:6px;font:inherit}label{display:inline-block;margin:5px 12px 5px 0}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.plot svg{width:100%;display:block}
svg text{fill:var(--muted);font:11px system-ui}.legend{display:flex;flex-wrap:wrap;gap:10px}
.legend span{color:var(--muted);font-size:13px}.legend i{display:inline-block;width:10px;
height:10px;border-radius:10px;margin-right:6px}.detail{min-height:35px;color:var(--muted)}
#candidate{overflow-wrap:anywhere}code{font-size:.88em}
@media(max-width:800px){main{padding:19px}.grid{grid-template-columns:1fr}}
@media(max-width:420px){main{padding:12px}.panel,.card{padding:10px}}
</style></head><body><main>
<header><h1>Multi-seed training research</h1>
<p class="muted" id="scope"></p></header><div class="cards" id="stats"></div>
<section><h2>Matched experiments</h2><div class="panel table" id="matrix"></div>
<div class="panel table" id="data-distribution"></div>
<div class="panel table" id="seeds"></div><div class="panel table" id="pairs"></div>
<p class="muted">Intervals resample the same puzzles across all three seeds within each board
size. Seed standard deviations describe variation between these three training runs.</p>
</section>
<section><h2>Learning dynamics</h2><div class="grid">
<div class="panel plot">
<label>Metric <select id="metric">
<option value="solve_rate">Validation solve rate</option>
<option value="kl_divergence">Validation KL</option>
<option value="set_nll">Validation set NLL</option>
<option value="correct_mass">Validation correct mass</option>
<option value="prediction_entropy">Validation prediction entropy</option>
<option value="conditional_peak">Top probability within correct set</option>
<option value="cross_entropy">Validation cross-entropy</option>
<option value="training_ce">Training cross-entropy</option>
<option value="clipping_frequency">Clipping frequency</option>
</select></label>
<label>Seed <select id="seed"><option value="mean">Three-seed mean</option>
<option>42</option><option>43</option><option>44</option></select></label>
<div id="curves"></div>
</div>
<div class="panel plot"><label>Optimized loss
<select id="loss-arm"></select></label><div id="loss"></div>
<p class="muted">The curves in this panel share one objective. Use common validation metrics
to compare conditions with different losses.</p></div>
</div>
<div class="panel table" id="thresholds"></div>
<p class="muted">Reach times are the first logged update meeting the threshold. A dash means
it was never reached. The compatible reused runs lack intermediate set NLL records.</p>
</section>
<section><h2>Board size and challenge groups</h2>
<label>Heatmap metric <select id="heat-metric">
<option value="solve_rate">Solve rate</option>
<option value="top1_accuracy">Top-1 accuracy</option>
</select></label><div class="panel table" id="heat"></div>
<div class="panel table" id="challenge"></div><div class="panel table" id="challenge-puzzles"></div>
</section>
<section><h2>Failure depth and probability concentration</h2>
<div class="grid"><div class="panel plot" id="failures"></div>
<div class="panel table" id="ranking"></div></div>
</section>
<section><h2>Legacy v0.1 validation regression</h2><div class="panel table" id="legacy"></div>
<div class="panel table" id="legacy-size"></div></section>
<section><h2>Phase 6D candidate</h2><div class="panel" id="candidate"></div></section>
</main>
<script id="data" type="application/json">__RESEARCH_DATA__</script>
<script>
"use strict";
const get=id=>document.getElementById(id);
const {protocol:p,result:r}=JSON.parse(get("data").textContent);
const arms=Object.keys(r.conditions), keys=["v1",...arms];
const colors={v1:"#c5b1f8",a:"#8fb6ff",b:"#65dbc9",c:"#ffa68e",d:"#f1c36c",e:"#d99bea"};
const seedColors={42:"#65dbc9",43:"#8fb6ff",44:"#ffa68e"};
const names={v1:"Frozen V1",a:"V2-A",b:"V2-B",c:"V2-C",d:"V2-D",e:"V2-E"};
const objectives={cross_entropy:"Soft-target CE",set_nll:"Set NLL",hybrid:"Hybrid α = 0.5"};
const pct=x=>x==null?"—":(100*x).toFixed(2)+"%";
const pp=x=>x==null?"—":(x>0?"+":"")+(100*x).toFixed(2)+" pp";
const spread=x=>x==null?"—":(100*x).toFixed(2)+" pp";
const fmt=x=>x==null?"—":x.toFixed(4);
const num=x=>x==null?"—":x.toLocaleString("en-US");
const add=(parent,tag,value)=>{
  const node=document.createElement(tag);
  if(value!==undefined)node.textContent=value;
  parent.append(node);return node;
};
const svg=(parent,tag,attributes,value)=>{
  const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attributes))node.setAttribute(k,v);
  if(value!==undefined)node.textContent=value;
  parent.append(node);return node;
};
get("scope").textContent="v1.0 validation · 500 puzzles and 6,000 states · "+
  "Seeds 42, 43, 44 · 4,500 updates per run · Reserved evaluation pending";
for(const [label,value] of [
  ["Experiment runs",r.new_training_runs+" new + "+(15-r.new_training_runs)+" reused"],
  ["Presentations per run","144,000"],["Frozen V1 solves",pct(r.baseline.rollout.solve_rate)],
  ["Selected condition",names[r.candidate.condition]],
  ["New training seconds",r.new_training_seconds.toFixed(1)]
]){
  const card=add(get("stats"),"div");card.className="card";
  add(card,"small",label);add(card,"strong",value);
}
function table(id,heading,rows){
  const parent=get(id);parent.replaceChildren();
  const table=add(parent,"table"), head=add(add(table,"thead"),"tr"), body=add(table,"tbody");
  heading.forEach(value=>add(head,"th",value).scope="col");
  for(const values of rows){
    const row=add(body,"tr");
    for(const value of values){
      const cell=add(row,"td",typeof value==="object"?value.label:value);
      if(typeof value==="object"){
        cell.className="heat";cell.style.background="rgba(80,210,191,"+(.04+.24*value.rate)+")";
      }
    }
  }
}
table("matrix",["Condition","Initialization","Training states","Objective","Mean solve","Seed SD",
  "Range","Top-1","Correct mass","KL","Set NLL"],arms.map(key=>{
    const config=p.matrix["v2_"+key+"_seed42"], c=r.conditions[key];
    return [names[key],config.initialization,config.provenance==="stratified"?"48,000":"67,456",
      objectives[config.objective],pct(c.mean_solve_rate),spread(c.sample_sd_solve_rate),
      pct(c.min_solve_rate)+"–"+pct(c.max_solve_rate),pct(c.validation.top1_accuracy),
      pct(c.validation.correct_mass),fmt(c.validation.kl_divergence),fmt(c.validation.set_nll)];
  }));
const quotas=p.matrix.v2_b_seed42.size_updates;
table("data-distribution",["Size","Stratified rows","Combined rows","Updates per run","Share"],
  Object.entries(quotas).map(([size,count])=>[size+" × "+size,
    num(p.eligible_by_size.a[size]),num(p.eligible_by_size.b[size]),num(count),pct(count/4500)]));
table("seeds",["Condition","Seed","Solved","Top-1","KL","Set NLL","Correct mass",
  "Train seconds","Peak allocated MiB","Peak reserved MiB","Source"],arms.flatMap(key=>
  Object.entries(r.runs[key]).map(([s,run])=>[
    names[key],s,run.final.rollout.solved+"/500",pct(run.final.states.all.top1_accuracy),
    fmt(run.final.states.all.kl_divergence),fmt(run.final.states.all.set_nll),
    pct(run.final.states.all.correct_mass),run.train_seconds.toFixed(1),
    run.peak_allocated_mib.toFixed(2),run.peak_reserved_mib.toFixed(2),
    run.checkpoint.reused?"Reused":"New CUDA run"
  ])));
table("pairs",["Comparison","Solve difference","95% puzzle interval","Seed 42","Seed 43",
  "Seed 44","Seed SD","7×7 and 8×8 difference"],
  Object.entries(r.paired_comparisons).map(([key,pair])=>{
    const [left,right]=key.split("_minus_"), s=pair.solve;
    return [names[left]+" vs "+names[right],pp(s.estimate),s.ci95.map(pp).join(" to "),
      ...[42,43,44].map(seed=>pp(s.per_seed[seed].difference)),
      spread(s.sample_sd_across_seed_differences),pp(pair.large_solve.estimate)];
  }));
function chart(id,series,format,maxStep=4500){
  const parent=get(id);parent.replaceChildren();
  const legend=add(parent,"div");legend.className="legend";
  const graph=svg(parent,"svg",{viewBox:"0 0 600 215",role:"img","aria-label":"Recorded metrics"});
  const detail=add(parent,"p","Focus or hover a point.");detail.className="detail";
  detail.setAttribute("aria-live","polite");
  const vals=series.flatMap(s=>s.points.map(([,y])=>y).filter(x=>x!=null));
  const upper=Math.max(.001,...vals)*1.06;
  const max=format===pct?Math.min(1,upper):upper;
  const px=step=>55+step/maxStep*520, py=value=>175-value/max*150;
  for(let i=0;i<=4;i++){
    const v=max*i/4,y=py(v);
    svg(graph,"line",{x1:55,x2:575,y1:y,y2:y,stroke:"#35495f"});
    svg(graph,"text",{x:48,y:y+4,"text-anchor":"end"},format(v));
  }
  for(let i=0;i<=3;i++){
    const value=maxStep*i/3;svg(graph,"text",{x:px(value),y:198,"text-anchor":"middle"},num(value));
  }
  for(const s of series){
    const mark=add(legend,"span");add(mark,"i").style.background=s.color;
    add(mark,"span",s.label);
    let segment=[];
    const draw=()=>{
      if(segment.length)svg(graph,"polyline",{points:segment.join(" "),fill:"none",
        stroke:s.color,"stroke-width":2});
      segment=[];
    };
    for(const [step,val] of s.points){
      if(val==null){draw();continue;}
      segment.push(px(step)+","+py(val));
      const dot=svg(graph,"circle",{cx:px(step),cy:py(val),r:4,fill:s.color,tabindex:0});
      const title=s.label+" · "+num(step)+" · "+format(val);
      svg(dot,"title",{},title);
      for(const event of ["focus","pointerenter"])dot.addEventListener(event,()=>{
        detail.textContent=title;
      });
    }
    draw();
  }
}
function value(row,metric){
  if(metric==="solve_rate")return row.validation.rollout.solve_rate;
  if(metric==="training_ce")return row.training?.metrics.cross_entropy;
  if(metric==="clipping_frequency")return row.training?.clipping_frequency;
  if(metric==="conditional_peak"){
    return row.validation.states.multiple_correct?.correct_conditional_peak;
  }
  return row.validation.states.all[metric];
}
function curves(){
  const metric=get("metric").value, seed=get("seed").value;
  const series=arms.map(key=>{
    const histories=Object.values(r.runs[key]).map(run=>run.history);
    const points=seed==="mean"?histories[0].map((row,i)=>{
      const ys=histories.map(h=>value(h[i],metric));
      return [row.step,ys.some(v=>v==null)?null:ys.reduce((a,b)=>a+b,0)/ys.length];
    }):r.runs[key][seed].history.map(row=>[row.step,value(row,metric)]);
    return {label:names[key],color:colors[key],points};
  });
  const frozen=value({validation:r.baseline},metric);
  if(frozen!=null)series.unshift({label:names.v1,color:colors.v1,points:[[0,frozen],[4500,frozen]]});
  const percentages=["solve_rate","correct_mass","clipping_frequency","conditional_peak"];
  chart("curves",series,percentages.includes(metric)?pct:fmt);
}
for(const id of ["metric","seed"])get(id).addEventListener("change",curves);
for(const arm of arms)add(get("loss-arm"),"option",names[arm]).value=arm;
function loss(){
  const arm=get("loss-arm").value, config=p.matrix["v2_"+arm+"_seed42"];
  chart("loss",Object.entries(r.runs[arm]).map(([seed,run])=>({
    label:"Seed "+seed+" · "+objectives[config.objective],color:seedColors[seed],
    points:run.history.map(row=>[row.step,row.training?.optimized_loss]),
  })),fmt);
}
get("loss-arm").addEventListener("change",loss);curves();loss();
table("thresholds",["Condition","Seed","First ≥50%","First ≥60%","First ≥70%"],
  arms.flatMap(key=>Object.entries(r.runs[key]).map(([seed,run])=>[
    names[key],seed,...["0.5","0.6","0.7"].map(t=>num(run.threshold_updates[t]))
  ])));
function heat(){
  const metric=get("heat-metric").value;
  table("heat",["Board size",...keys.map(k=>names[k])],
    Object.keys(r.baseline.rollout_by_size).map(size=>[
      size+" × "+size,...keys.map(key=>{
        const v=key==="v1"?(metric==="solve_rate"?r.baseline.rollout_by_size[size].solve_rate:
          r.baseline.states["size_"+size].top1_accuracy):r.conditions[key].by_size[size][metric];
        return {label:pct(v),rate:v};
      })
    ]));
}
get("heat-metric").addEventListener("change",heat);heat();
const stateNames={mixed_choice:"Mixed choice",no_forced_move:"No forced move",
no_singleton_move:"No singleton move",intermediate_depth:"Intermediate depth",
zero_singleton_board:"Zero-singleton boards",at_most_one_singleton_board:"At most one singleton",
size_7_or_8:"7×7 and 8×8",high_search_cost:"High search cost",multiple_correct:"Multiple correct"};
table("challenge",["Top-1 challenge group","States",...keys.map(k=>names[k])],
  Object.entries(stateNames).map(([key,label])=>[
    label,r.baseline.states[key].samples,...keys.map(k=>pct(k==="v1"?
    r.baseline.states[key].top1_accuracy:r.conditions[k].state_challenges[key].top1_accuracy))
  ]));
table("challenge-puzzles",["Solve challenge group","Puzzles",...keys.map(k=>names[k])],
  Object.keys(r.baseline.rollout_challenges).map(key=>[
    stateNames[key],r.baseline.rollout_challenges[key].puzzles,...keys.map(k=>pct(k==="v1"?
    r.baseline.rollout_challenges[key].solve_rate:r.conditions[k].puzzle_challenges[key].solve_rate))
  ]));
chart("failures",keys.map(key=>({
  label:names[key],color:colors[key],points:Array.from({length:8},(_,d)=>[
    d,key==="v1"?(r.baseline.rollout.first_error_depths[d]||0):
      Object.values(r.runs[key]).reduce((n,e)=>n+(e.final.rollout.first_error_depths[d]||0),0)/3
  ])
})),num,7);
add(get("failures"),"p","Queens placed before first error · Mean puzzle count across seeds.");
table("ranking",["Condition","Correct-only peak¹","Correct-only entropy¹","Best correct in top 3²"],
  keys.map(key=>{
    const group=key==="v1"?[r.baseline.states.multiple_correct]:
      Object.values(r.runs[key]).map(e=>e.final.states.multiple_correct);
    const ranking=key==="v1"?[r.baseline_ranking]:Object.values(r.runs[key]).map(e=>e.ranking);
    const avg=(rows,name)=>rows.reduce((sum,row)=>sum+row[name],0)/rows.length;
    return [names[key],pct(avg(group,"correct_conditional_peak")),
      fmt(avg(group,"correct_conditional_entropy")),pct(avg(ranking,"best_correct_in_top3"))];
  }));
add(get("ranking"),"p","¹ States with multiple correct moves. ² First errors in rollouts.");
table("legacy",["Condition","Legacy solve rate","Legacy top-1","Solve change vs V1"],keys.map(key=>{
  const v=key==="v1"?{solve_rate:r.baseline_legacy.rollout.solve_rate,
    top1_accuracy:r.baseline_legacy.states.all.top1_accuracy}:r.conditions[key].legacy;
  return [names[key],pct(v.solve_rate),pct(v.top1_accuracy),
    pp(v.solve_rate-r.baseline_legacy.rollout.solve_rate)];
}));
table("legacy-size",["Legacy top-1 by size",...keys.map(k=>names[k])],
  Object.keys(r.baseline_legacy.rollout_by_size).map(size=>[
    size+" × "+size,...keys.map(k=>pct(k==="v1"?
    r.baseline_legacy.states["size_"+size].top1_accuracy:r.conditions[k].legacy.by_size[size].top1_accuracy))
  ]));
const candidate=get("candidate"), ck=r.candidate.checkpoint;
add(candidate,"h3",ck.run+" · Update "+num(ck.step));
add(candidate,"p","Highest three-seed validation mean · "+
  pct(r.candidate.mean_validation_solve_rate));
add(candidate,"code",ck.path);
add(candidate,"p","SHA-256 "+ck.checkpoint_sha256);
</script></body></html>
"""

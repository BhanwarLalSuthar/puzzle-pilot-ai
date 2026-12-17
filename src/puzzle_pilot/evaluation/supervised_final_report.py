"""Render the standalone Phase 6D report from checked, saved observations."""

import json
from pathlib import Path

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.training.fine_tuning_source import identity_digest
from puzzle_pilot.training.run_files import atomic_text

from .replay_dashboard import REPLAY_DRAWING, REPLAY_STYLES


def verify_report(protocol: dict, result: dict, replays: dict, resources: dict) -> None:
    """Check that archived outcomes, statistics and replay panels agree."""
    digest = identity_digest(protocol)
    if digest != result["protocol_sha256"] or digest != resources["protocol_sha256"]:
        raise ValueError("Report inputs belong to different protocols")
    expected = protocol["design"]["expected_puzzles"]
    if (
        len(replays) != expected
        or result["calibration"]["states"] != protocol["design"]["expected_states"]
    ):
        raise ValueError("Unexpected report coverage")
    for name in ("v1", "v2d"):
        total = sum(entry["paths"][name]["status"] == "SOLVED" for entry in replays.values())
        if total != result["policies"][name]["solved"]:
            raise ValueError("Report replay and solve counts differ")
        for size, scores in result["by_size"][name].items():
            subset = [p for p in replays.values() if str(p["size"]) == size]
            if (
                len(subset) != scores["puzzles"]
                or sum(p["paths"][name]["status"] == "SOLVED" for p in subset) != scores["solved"]
            ):
                raise ValueError("Report replay by size disagrees with analysis")
    pairs = result["statistics"]["paired_solve"]
    for comparison in pairs.values():
        if comparison["pairs"].keys() != replays.keys():
            raise ValueError("Report pairs and replays differ")
        if any(
            comparison["pairs"][key]["primary"] != (row["paths"]["v2d"]["status"] == "SOLVED")
            for key, row in replays.items()
        ):
            raise ValueError("Report paired outcomes disagree with V2-D replays")
    if result["failures"]["failed_puzzles"] != sum(
        row["paths"]["v2d"]["first_error"] is not None for row in replays.values()
    ):
        raise ValueError("Failure counts disagree with first-error replay annotations")


def generate_report(directory: Path) -> Path:
    """Verify the raw captures and package both replay boards in a single local file."""
    protocol = read_json(directory / "evaluation_protocol.json")
    result = read_json(directory / "analysis.json")
    replays = read_json(directory / "replays.json")
    resources = read_json(directory / "resources.json")
    verify_report(protocol, result, replays, resources)
    if any(
        sha256_file(directory / name) != expected
        for name, expected in result["capture_sha256"].items()
    ):
        raise ValueError("Raw data changed after analysis")
    for row in replays.values():
        for trace in row["paths"].values():
            for step in trace["steps"]:
                step.pop("logits", None)
    data = json.dumps(
        {
            "design": protocol["design"],
            "result": result,
            "replays": replays,
            "resources": resources,
        },
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    path = directory / "supervised_final_report.html"
    atomic_text(path, HTML.replace("__DATA__", data))
    return path


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PuzzlePilot AI | Final supervised evaluation</title>
<style>
__STYLES__
.board-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:12px}
.board-pair article{min-width:0}.board-pair h3{text-align:center}
.replay-state{min-height:3.5em;text-align:center}.warning{color:var(--warn)}
.compact{margin-top:8px}.hash{overflow-wrap:anywhere}
@media(max-width:675px){.board-pair{grid-template-columns:1fr}}
</style></head><body><main>
<header><h1>Final supervised evaluation</h1><p class="sub" id="identity"></p></header>
<div class="stats" id="stats"></div>
<section><h2>Validation and independent test</h2>
<div class="panel data-table" id="generalization"></div>
<div class="panel data-table" id="size-results"></div>
<div class="panel data-table" id="challenges"></div>
<div class="controls"><label>Action subset <select id="action-group"></select></label></div>
<div class="panel data-table" id="action-metrics"></div>
</section>
<section><h2>Matched test policies</h2>
<div class="panel data-table" id="policies"></div><div class="panel data-table" id="pairs"></div>
<p class="help">Dataset-weighted results count every puzzle equally. Macro results count every
board size equally. The intervals resample puzzles within board size. Heuristic rates first
average 100 trials for each puzzle. Heuristic action accuracy is the exact expectation of its
observable rule. Matched comparisons use one frozen checkpoint per model.</p>
</section>
<section><h2>Recorded test replays</h2>
<div class="controls">
<label>V2-D outcome <select id="outcome"><option value="all">All outcomes</option>
<option value="solved">Solved</option><option value="failed">Failed</option></select></label>
<label>Size <select id="size"><option value="all">All sizes</option></select></label>
<label>Puzzle <select id="puzzle"></select></label>
<button id="prev" type="button">Previous step</button>
<button id="next" type="button">Next step</button>
<button id="play" type="button">Play</button><button id="pause" type="button">Pause</button>
</div>
<div class="controls">
<label><input type="checkbox" id="heat" checked> Probability heatmap</label>
<label><input type="checkbox" id="solution"> Reference solution</label>
<label><input type="checkbox" id="highlight" checked> First incorrect placement</label>
</div>
<p class="help">The boards replay recorded model choices. The reference and incorrect-placement
highlight are derived retrospectively from the expert solution.</p>
<p class="sub" id="step-info" aria-live="polite"></p><div class="board-pair" id="boards"></div>
</section>
<section><h2>Failure investigation</h2><div class="stats" id="failure-stats"></div>
<div class="charts"><div class="panel data-table" id="depth"></div>
<div class="panel data-table" id="ranks"></div></div>
<div class="panel data-table" id="failures"></div></section>
<section><h2>Decision confidence</h2><div class="stats" id="confidence-stats"></div>
<p class="help">Selected-action probability is part of a distribution over legal actions.
Multiple moves can preserve solvability. The uniform-correct reference has perfect action
correctness with selected probability 1 divided by the number of correct alternatives.
Confidence by rollout outcome is observational and latest consistent states can occur at
different depths.</p>
<div class="panel data-table" id="confidence"></div>
<div class="panel data-table" id="concentration"></div>
</section>
<section><h2>Inference resources</h2><div class="stats" id="resources"></div>
<div class="panel data-table" id="timing"></div>
<p class="help">Forward timings use device-resident input. End-to-end decision timings include
feature encoding, transfers, masking, and copying the result back. Timings are per batch.
Throughput divides batch size by median forward duration.</p>
</section></main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const get=id=>document.getElementById(id);
const {design,result:r,replays,resources}=JSON.parse(get("data").textContent);
const labels={v1:"Frozen V1",v2b:"V2-B",v2d:"V2-D",forced:"Forced-move-first",
  singleton:"Singleton-first",random:"Uniform random legal"};
const pct=v=>v==null?"—":(100*v).toFixed(2)+"%";
const pp=v=>v==null?"—":(v>0?"+":"")+(100*v).toFixed(2)+" pp";
const num=(v,d=3)=>v==null?"—":Number(v).toFixed(d);
const ci=(v,format=pct)=>v==null?"—":v.map(format).join(" to ");
const add=(parent,tag,value)=>{
  const n=document.createElement(tag);if(value!==undefined)n.textContent=String(value);
  parent.append(n);return n;
};
const svg=(parent,tag,attrs,value)=>{
  const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
  if(value!==undefined)n.textContent=String(value);
  parent.append(n);return n;
};
function table(id,heads,rows){
  const target=get(id);target.replaceChildren();
  const t=add(target,"table"),hr=add(add(t,"thead"),"tr"),body=add(t,"tbody");
  heads.forEach(h=>add(hr,"th",h).scope="col");
  for(const row of rows){const tr=add(body,"tr");row.forEach(v=>add(tr,"td",v));}
}
function cards(id,values){
  for(const [label,value] of values){
    const c=add(get(id),"div");c.className="card";
    add(c,"small",label);add(c,"strong",value);
  }
}
const d=r.policies.v2d,s=r.state_metrics.v2d.all,stats=r.statistics,g=r.generalization;
const primary=stats.paired_solve[design.primary_comparison],f=r.failures,c=r.calibration;
const id=design.checkpoints.v2d;
get("identity").textContent="V2-D · seed 42 · "+id.source_update+
  " updates · "+id.parameters.toLocaleString()+" parameters · v1.0 test";
get("identity").title=id.sha256;
cards("stats",[
  ["Complete greedy solves",d.solved+"/"+d.distinct_puzzles],
  ["Dataset-weighted solve",pct(d.solve_rate)],["Wilson 95% interval",ci(stats.wilson_ci95)],
  ["Puzzle bootstrap",ci(stats.policy_solve.v2d.dataset_weighted.ci95)],
  ["Equal-size macro solve",pct(d.macro_solve_rate)],["Top-1 action accuracy",pct(s.top1_accuracy)],
  ["Primary paired gain",pp(primary.estimate)],["Primary paired interval",ci(primary.ci95,pp)]
]);
const genRows=[["Puzzle solves",g.rollout.validation.puzzles,g.rollout.test.distinct_puzzles,
  pct(g.rollout.validation.solve_rate),pct(g.rollout.test.solve_rate),pp(g.rollout.test_minus_validation.solve_rate)]];
for(const [key,label,format,delta] of [
  ["top1_accuracy","Top-1 action accuracy",pct,pp],
  ["correct_mass","Correct probability mass",pct,pp],
  ["kl_divergence","Uniform-target KL",num,num]
]){
  const a=g.states.all;
  genRows.push([label,a.validation.samples,a.test.samples,
    format(a.validation[key]),format(a.test[key]),delta(a.test_minus_validation[key])]);
}
table("generalization",
  ["Metric","Validation n","Test n","Validation","Test","Test minus validation"],genRows);
table("size-results",["Board size","Test puzzles","V2-D validation solve","V2-D test solve",
  "Solve change","V2-D test top-1","Top-1 change","V2-D solve interval",
  ...Object.keys(r.policies).filter(k=>k!=="v2d").map(k=>labels[k]+" solve")],
  Object.entries(g.rollout_by_size).map(([size,row])=>[
    size+" × "+size,row.test.puzzles,pct(row.validation.solve_rate),pct(row.test.solve_rate),
    pp(row.test_minus_validation.solve_rate),pct(g.states["size_"+size].test.top1_accuracy),
    pp(g.states["size_"+size].test_minus_validation.top1_accuracy),ci(stats.v2d_solve_by_size[size].ci95),
    ...Object.keys(r.policies).filter(k=>k!=="v2d").map(k=>pct(r.by_size[k][size].solve_rate))
  ]));
const pretty=k=>k.replaceAll("_"," ");
table("challenges",["Previously defined challenge","Metric","Validation n","Test n",
  "Validation","Test","Change"],[
  ...["empty","mixed_choice","no_singleton_move","no_forced_move","intermediate_depth"].map(name=>{
    const a=g.states[name];return [pretty(name),"Top-1",a.validation.samples,a.test.samples,
      pct(a.validation.top1_accuracy),pct(a.test.top1_accuracy),pp(a.test_minus_validation.top1_accuracy)];
  }),
  ...Object.entries(g.rollout_challenges).map(([name,a])=>[pretty(name),"Solve",
    a.validation.puzzles,a.test.puzzles,pct(a.validation.solve_rate),pct(a.test.solve_rate),
    pp(a.test_minus_validation.solve_rate)])
]);
const groupSelect=get("action-group");
for(const k of Object.keys(r.state_metrics.v2d))add(groupSelect,"option",pretty(k)).value=k;
function showAction(){
  const chosen=groupSelect.value||"all";
  table("action-metrics",["Policy","States","Top-1","Top-3","Cross-entropy","Target entropy","KL",
    "Set NLL","Correct mass","Incorrect mass","Prediction entropy","Invalid actions"],
    Object.entries(r.state_metrics).map(([name,groups])=>{
      const x=groups[chosen];
      return [labels[name],x.samples,pct(x.top1_accuracy),pct(x.top3_accuracy),
        num(x.cross_entropy),num(x.target_entropy),num(x.kl_divergence),num(x.set_nll),
        pct(x.correct_mass),pct(x.incorrect_legal_mass),num(x.prediction_entropy),pct(x.invalid_action_rate)];
    }));
}
groupSelect.addEventListener("change",showAction);showAction();
table("policies",["Policy","Episodes","Top-1","Solved per 500","Solve","95% bootstrap","Macro",
  "Dead end","Invalid","Mean moves","Episode ms (median NN / mean rule)"],
  Object.entries(r.policies).map(([name,p])=>[
    labels[name],p.episodes,pct(p.all.top1_accuracy),num(p.solve_rate*p.distinct_puzzles,2),
    pct(p.solve_rate),ci(stats.policy_solve[name].dataset_weighted.ci95),pct(p.macro_solve_rate),
    pct(p.dead_end_rate),pct(p.invalid_action_rate),num(p.mean_moves,2),
    num(p.timing?.episode_ms.median??p.mean_episode_ms,2)
  ]));
table("pairs",
  ["V2-D compared with","Role","Solve difference","95% paired interval","Wins","Losses","Ties"],
  Object.entries(stats.paired_solve).map(([name,p])=>[labels[name],
    name===design.primary_comparison?"Primary":"Secondary",pp(p.estimate),ci(p.ci95,pp),
    p.primary_favored,p.comparison_favored,p.equal]));
cards("failure-stats",[["Failed puzzles",f.failed_puzzles],
  ["Best correct ranked second",pct(f.rank_second_rate)],
  ["Best correct in top three",pct(f.rank_top3_rate)],
  ["Ignored forced move",pct(f.ignored_forced_rate)],
  ["Ignored singleton move",pct(f.ignored_singleton_rate)]]);
table("depth",["Queens before first error","Failed puzzles"],Object.entries(f.depth_counts));
table("ranks",["Best correct rank at first error","Failed puzzles"],Object.entries(f.rank_counts));
table("failures",["Puzzle","Size","Mode","Singletons","Search nodes","Queens placed",
  "Incorrect action",
  "Selected probability","Best correct action","Rank","Correct mass","Forced available",
  "Singleton available","Logit gap","Later moves"],f.failures.map(x=>[x.puzzle_id,x.size,
    x.generation_mode,x.singleton_count,x.search_nodes,x.depth,coordinate(x.selected,x.size),
    pct(x.selected_probability),coordinate(x.best_correct_action,x.size),x.best_correct_rank,
    pct(x.correct_probability_mass),x.available_forced.length,x.available_singletons.length,
    num(x.logit_gap),x.subsequent_moves]));
cards("confidence-stats",[["Soft-target Brier",num(c.soft_target_brier,6)],
  ["Mean selected probability",pct(c.mean_selected_probability)],
  ["Selected-action correctness",pct(c.empirical_accuracy)],
  ["Correct mass",pct(c.mean_correct_mass)]]);
table("confidence",["Confidence bucket","States","Mean confidence","Accuracy","Correct mass",
  "Uniform-target reference states","Uniform-target probability"],
  c.policy_reliability.map((x,i)=>[pct(x.lower)+" to "+pct(x.upper),x.states,pct(x.mean_confidence),
    pct(x.accuracy),pct(x.mean_correct_mass),c.target_reference_reliability[i].states,
    pct(c.target_reference_reliability[i].mean_confidence)]));
table("concentration",["Size","Outcome","Puzzles","Empty-board confidence",
  "Latest consistent confidence","Mean consistent confidence"],cRows());
function cRows(){
  return f.concentration_by_outcome.map(x=>[x.size,x.status,x.puzzles,pct(x.empty_confidence),
    pct(x.latest_consistent_confidence),pct(x.mean_consistent_confidence)]);
}
cards("resources",[["Parameters (bytes)",resources.parameter_bytes.toLocaleString()],
  ["Training checkpoint (bytes)",resources.checkpoint_bytes.toLocaleString()],
  ["Portable weights (bytes)",resources.export_bytes.toLocaleString()]]);
table("timing",["Device","Board size","Batch","Forward median ms","Forward P95 ms","Boards/s",
  "Encoding median ms","E2E median ms","E2E P95 ms","CUDA allocated MiB","CUDA reserved MiB"],
  resources.rows.map(x=>[x.device.toUpperCase(),x.size,x.batch,num(x.forward.median_ms),
    num(x.forward.p95_ms),num(x.forward_boards_per_second,0),num(x.encoding.median_ms),
    num(x.end_to_end.median_ms),num(x.end_to_end.p95_ms),num(x.peak_allocated_mib),num(x.peak_reserved_mib)]));
__DRAWING__
const registry=Object.entries(replays),panels={};
const sizeSelect=get("size"),puzzleSelect=get("puzzle"),outcome=get("outcome");
for(const size of Object.keys(design.puzzles_by_size)){
  add(sizeSelect,"option",size+" × "+size).value=size;
}
for(const name of ["v1","v2d"]){
  const box=add(get("boards"),"article");box.className="panel";
  add(box,"h3",labels[name]);
  const board=svg(box,"svg",{id:"board-"+name,class:"board",viewBox:"0 0 420 420",role:"img"});
  const info=add(box,"p");info.className="replay-state";
  panels[name]={board,info};
}
let current=null,step=0,timer=null;
const end=()=>current?Math.max(...Object.values(current.paths).map(t=>t.steps.length-1)):0;
function stop(){if(timer!==null)clearInterval(timer);timer=null;}
function render(){
  get("prev").disabled=!current||step===0;get("next").disabled=!current||step===end();
  get("play").disabled=!current||timer!==null;get("pause").disabled=timer===null;
  get("step-info").textContent=current?"Puzzle "+current.puzzle_id+" · Step "+step+" of "+end():
    "No puzzles match these filters";
  for(const [name,{board,info}] of Object.entries(panels)){
    board.replaceChildren();
    if(!current){info.textContent="";continue;}
    const t=current.paths[name], position=Math.min(t.steps.length-1,step), m=t.steps[position];
    drawReplayBoard(board,t,position,{
      heat:get("heat").checked,solution:get("solution").checked,highlight:get("highlight").checked
    });
    const error=get("highlight").checked&&t.first_error&&position===t.first_error.depth;
    info.classList.toggle("warning",!!error);
    info.textContent=m.selected===null?t.status.replaceAll("_"," "):
      (error?"First incorrect placement · ":"Selected ")+coordinate(m.selected,t.size)+
      " · "+pct(m.probabilities[m.selected]);
  }
}
function setPuzzle(){stop();step=0;current=replays[puzzleSelect.value]||null;render();}
function filter(){
  const previous=puzzleSelect.value;
  puzzleSelect.replaceChildren();
  const choices=registry.filter(([,p])=>
    (sizeSelect.value==="all"||sizeSelect.value===String(p.size))&&
    (outcome.value==="all"||(p.paths.v2d.status==="SOLVED")===(outcome.value==="solved")));
  for(const [key,p] of choices)add(puzzleSelect,"option","Puzzle "+p.puzzle_id).value=key;
  if(choices.some(([key])=>key===previous))puzzleSelect.value=previous;
  setPuzzle();
}
function move(delta){step=Math.max(0,Math.min(end(),step+delta));if(step===end())stop();render();}
outcome.addEventListener("change",filter);sizeSelect.addEventListener("change",filter);
puzzleSelect.addEventListener("change",setPuzzle);
get("prev").addEventListener("click",()=>{stop();move(-1);});
get("next").addEventListener("click",()=>{stop();move(1);});
get("pause").addEventListener("click",()=>{stop();render();});
get("play").addEventListener("click",()=>{
  if(!current||timer!==null)return;if(step===end())step=0;
  timer=setInterval(()=>move(1),750);render();
});
for(const key of ["heat","solution","highlight"])get(key).addEventListener("change",render);
filter();
</script></body></html>
""".replace("__STYLES__", REPLAY_STYLES).replace("__DRAWING__", REPLAY_DRAWING)

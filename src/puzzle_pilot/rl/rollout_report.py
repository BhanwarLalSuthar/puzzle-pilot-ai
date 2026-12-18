"""Render the offline Phase 7B diagnostic dashboard from measured artifacts."""

import json
import math
from pathlib import Path

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.replay_dashboard import REPLAY_DRAWING, REPLAY_STYLES
from puzzle_pilot.training.run_files import atomic_text

from .diagnostics import POLICIES, reward_summary


def verify_results(rewards: dict, performance: dict, validation: dict) -> None:
    """Verify that tables and trajectory examples agree with the archived observations."""
    if not rewards["by_size"] or len(performance["cases"]) != 45 or validation["puzzles"] != 500:
        raise ValueError("Expected all measured report cases and validation puzzles")
    for size, group in rewards["by_size"].items():
        schedule = group["schedule"]
        if len(schedule) != rewards["episodes_per_case"] or set(group["policies"]) != set(POLICIES):
            raise ValueError("Incomplete matched reward cases")
        for result in group["policies"].values():
            raw = result["raw"]
            if [row["puzzle_index"] for row in raw["episodes"]] != schedule:
                raise ValueError("The report's policy episodes differ from the matched schedule")
            summary = reward_summary(raw)
            saved = result["summary"]
            for name in ("length_counts", "return_counts"):
                summary[name] = {str(key): value for key, value in summary[name].items()}
            if summary != saved:
                raise ValueError("Report reward summaries disagree with completed episodes")
            for reason, trace in result["traces"].items():
                actions = trace["steps"][:-1]
                if (
                    trace["size"] != int(size)
                    or trace["return"] != sum(s["reward"] for s in actions)
                    or not any(
                        e["puzzle_index"] == trace["puzzle_index"]
                        and e["end_reason"] == reason
                        and e["total_reward"] == trace["return"]
                        and e["length"] == len(actions)
                        for e in raw["episodes"]
                    )
                    or any(
                        s["selected"] not in s["legal"]
                        or not math.isclose(sum(s["probabilities"]), 1.0, abs_tol=1e-6)
                        for s in actions
                    )
                ):
                    raise ValueError("A representative trace disagrees with recorded outcomes")
    if any(
        trial["transitions"] != case["num_envs"] * performance["horizon"]
        for case in performance["cases"]
        for trial in case["trials"]
    ):
        raise ValueError("The report benchmark includes non-transition rollout rows")


def generate_report(directory: Path) -> Path:
    rewards = read_json(directory / "reward_sparsity.json")
    performance = read_json(directory / "benchmark.json")
    validation = read_json(directory / "validation.json")
    verify_results(rewards, performance, validation)
    model = {
        "by_size": {
            size: {
                key: {
                    "metrics": row["raw"]["metrics"],
                    "summary": row["summary"],
                    "traces": row["traces"],
                }
                for key, row in group["policies"].items()
            }
            for size, group in rewards["by_size"].items()
        },
        "perf": performance,
        "validation": validation,
        "episodes": rewards["episodes_per_case"],
    }
    data = json.dumps(model, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path = directory / "rollout_analysis.html"
    atomic_text(path, HTML.replace("__DATA__", data))
    return path


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PuzzlePilot AI | Rollout analysis</title>
<style>__STYLES__
.stretch{grid-column:1/-1}.reward{color:var(--cyan)}.positive{background:var(--cyan)}
.negative{background:var(--warn)}.steady{background:#45566d}
.reward-block{display:flex;gap:4px;margin-top:8px;flex-wrap:wrap}
.reward-block span{color:#111827;text-align:center;padding:4px 9px;border-radius:5px}
.reward-block .steady{color:var(--ink)}
.reward-block [aria-current=true]{outline:2px solid var(--ink)}
</style></head><body><main>
<header><h1>Rollout analysis</h1><p class="sub" id="provenance"></p></header>
<div class="stats" id="stats"></div>
<section><h2>Matched policy comparison</h2>
<div class="panel data-table" id="policy-summary"></div>
<p class="help">Training-layout results use matching puzzle schedules within each size.
Greedy uses a deterministic behavior policy with zero entropy.</p></section>
<section><h2>Reward sparsity</h2>
<div class="controls">
<label>Policy <select id="policy"></select></label>
<label>Board size <select id="size"></select></label>
<label>Recorded outcome <select id="outcome">
<option value="solved">Solved</option><option value="dead_end">Dead end</option>
</select></label></div>
<div class="charts">
<article class="panel"><h3>Transition rewards</h3><div class="chart" id="rewards"></div></article>
<article class="panel"><h3>Episode lengths</h3><div class="chart" id="lengths"></div></article>
<article class="panel stretch"><h3>Episode returns</h3>
<div class="chart" id="returns"></div></article>
<div class="panel data-table stretch" id="discounts"></div></div>
</section>
<section><h2>Recorded trajectory</h2>
<div class="replay">
<div class="panel"><svg id="board" class="board" viewBox="0 0 420 420" role="img"></svg></div>
<div class="panel details">
<h3 id="trace-title"></h3><div class="controls">
<button id="prev" type="button">Previous transition</button>
<button id="next" type="button">Next transition</button>
<label><input type="checkbox" id="heat" checked> Action probabilities</label></div>
<div class="reward-block" id="reward-path"></div><dl id="step-info" aria-live="polite"></dl>
<p class="help">The heatmap shows the behavior policy used to select the recorded action.</p>
</div></div>
</section>
<section><h2>Environment and policy throughput</h2>
<div class="controls"><label>Board size <select id="bench-size"></select></label></div>
<div class="panel data-table" id="throughput"></div>
<div class="panel data-table" id="stages"></div>
<p class="help">Throughput comes from uninstrumented timed rollouts. Stage timings come from
separate profiled rollouts. CUDA memory is allocator usage. Buffer memory counts CPU tensors.</p>
</section></main>
<script type="application/json" id="data">__DATA__</script><script>
"use strict";
const get=id=>document.getElementById(id);
const d=JSON.parse(get("data").textContent);
const names={uniform:"Uniform legal",random_net:"Random V1",v2d_stochastic:"V2-D stochastic",
  v2d_greedy:"V2-D greedy"};
const pct=x=>x==null?"—":(100*x).toFixed(2)+"%";
const num=(x,k=2)=>x==null?"—":Number(x).toFixed(k);
const add=(p,t,v)=>{const node=document.createElement(t);if(v!==undefined)node.textContent=v;
  p.append(node);return node;};
const svg=(p,tag,attrs,value)=>{
  const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
  if(value!==undefined)node.textContent=value;p.append(node);return node;
};
function table(id,head,rows){
  const target=get(id);target.replaceChildren();
  const t=add(target,"table"),hr=add(add(t,"thead"),"tr"),body=add(t,"tbody");
  head.forEach(h=>add(hr,"th",h).scope="col");
  rows.forEach(row=>{const tr=add(body,"tr");row.forEach(v=>add(tr,"td",v));});
}
function bar(parent,label,ratio,formatted,color){
  const row=add(parent,"div");row.className="bar-row";
  add(row,"span",label);const track=add(row,"div");track.className="track";
  const fill=add(track,"div");fill.className="fill";fill.style.width=100*ratio+"%";
  if(color)fill.style.background=color;
  add(row,"span",formatted);
}
const sizes=Object.keys(d.by_size),policies=Object.keys(names);
const all=sizes.flatMap(size=>policies.map(key=>[size,key,d.by_size[size][key]]));
const episodes=all.reduce((a,[,,x])=>a+x.metrics.episodes.completed,0),
  transitions=all.reduce((a,[,,x])=>a+x.metrics.transitions.count,0);
get("provenance").textContent="v1.0 training layouts · "+d.episodes+" episodes per policy and size";
for(const [label,value] of [["Episodes",episodes],["Real transitions",transitions],
  ["Frozen validation solves",d.validation.solved+"/"+d.validation.puzzles]]){
  const card=add(get("stats"),"div");card.className="card";
  add(card,"small",label);add(card,"strong",String(value));
}
table("policy-summary",["Size","Policy","Puzzles","Solves","Solve rate","Mean return",
  "Successful transitions","Positive reward","Entropy (nats)","First success",
  "Longest success gap","Batches with a solve"],all.map(([size,key,x])=>{
    const e=x.metrics.episodes,t=x.metrics.transitions,s=x.summary;
    return [size+" × "+size,names[key],s.distinct_puzzles,e.solved,
      pct(e.solve_rate),num(e.mean_return),
      pct(s.successful_transition_fraction),pct(t.positive_frequency),num(t.mean_entropy),
      s.first_success_episode??"—",s.longest_success_free_run,pct(s.fraction_batches_with_success)];
  }));
__DRAWING__
const policy=get("policy"),size=get("size"),outcome=get("outcome"),board=get("board");
for(const p of policies)add(policy,"option",names[p]).value=p;
for(const n of sizes)add(size,"option",n+" × "+n).value=n;
for(const n of [...new Set(d.perf.cases.map(x=>x.size))]){
  add(get("bench-size"),"option",n+" × "+n).value=n;
}
policy.value="v2d_stochastic";
let position=0;
function selection(){return d.by_size[size.value][policy.value];}
function showReward(){
  const row=selection(),t=row.metrics.transitions,e=row.metrics.episodes,s=row.summary;
  const p=get("rewards"),lengths=get("lengths"),returns=get("returns");
  p.replaceChildren();lengths.replaceChildren();returns.replaceChildren();
  for(const [label,key,color] of [["Positive","positive","var(--cyan)"],
    ["Negative","negative","var(--warn)"],["Zero","zero",null]]){
    bar(p,label,t[key+"_frequency"],pct(t[key+"_frequency"]),color);
  }
  for(const [length,count] of Object.entries(s.length_counts)){
    bar(lengths,length+" placements",count/e.completed,String(count));
  }
  for(const [value,count] of Object.entries(s.return_counts)){
    bar(returns,"Return "+Number(value),count/e.completed,String(count));
  }
  table("discounts",["Gamma","Mean first-state return · solved","Mean first-state return · failed",
    "Episode return variance","Positive MC trajectories","Mean episode length"],
    Object.entries(s.first_state_return).map(([gamma,g])=>[
      gamma,num(g.solved,4),num(g.failed,4),num(s.episode_return_variance,4),
      pct(s.positive_monte_carlo_trajectory_rate),num(e.mean_length)
    ]));
}
function render(){
  const t=selection().traces[outcome.value], info=get("step-info"),rewards=get("reward-path");
  board.replaceChildren();info.replaceChildren();rewards.replaceChildren();
  get("prev").disabled=!t||position===0;get("next").disabled=!t||position===t.steps.length-1;
  if(!t){get("trace-title").textContent="No recorded episode with this outcome";return;}
  const m=t.steps[position];
  get("trace-title").textContent="Puzzle "+t.puzzle_index+" · "+t.status.replaceAll("_"," ");
  drawReplayBoard(board,t,position,{heat:get("heat").checked});
  for(const [i,s] of t.steps.slice(0,-1).entries()){
    const span=add(rewards,"span",s.reward>0?"+1":String(s.reward));
    span.className=s.reward>0?"positive":s.reward<0?"negative":"steady";
    span.setAttribute("aria-current",i===position);
  }
  for(const [label,value] of [["Transition",position+" / "+(t.steps.length-1)],
    ["Action",coordinate(m.selected,t.size)],
    ["Action probability",m.selected==null?"—":pct(m.probabilities[m.selected])],
    ["Immediate reward",m.reward??"—"],["Episode return",t.return]]){
    add(info,"dt",label);add(info,"dd",String(value));
  }
}
function showBench(){
  const rows=d.perf.cases.filter(x=>String(x.size)===get("bench-size").value);
  table("throughput",["Policy","Device","Environments","Transitions/s","Episodes/s",
    "CPU buffer MiB","Peak CUDA allocated MiB","Peak CUDA reserved MiB"],
    rows.map(x=>[names[x.policy],x.device,x.num_envs,num(x.transitions_per_second,0),
      num(x.episodes_per_second,0),num(x.cpu_buffer_bytes/1048576),
      num(x.peak_cuda_allocated_bytes==null?null:x.peak_cuda_allocated_bytes/1048576),
      num(x.peak_cuda_reserved_bytes==null?null:x.peak_cuda_reserved_bytes/1048576)]));
  const stages=["environment","inference","sampling","h2d","d2h","buffer"];
  table("stages",["Policy","Device","Environments","Environment ms","Inference ms","Sampling ms",
    "H2D ms","D2H ms","Storage ms"],rows.map(x=>[names[x.policy],x.device,x.num_envs,
      ...stages.map(k=>num(x.mean_stage_ms_per_batch[k],3))]));
}
for(const el of [policy,size])el.addEventListener("change",()=>{position=0;showReward();render();});
outcome.addEventListener("change",()=>{position=0;render();});
get("heat").addEventListener("change",render);
get("prev").addEventListener("click",()=>{if(position>0)position--;render();});
get("next").addEventListener("click",()=>{
  const trace=selection().traces[outcome.value];
  if(trace&&position<trace.steps.length-1)position++;
  render();
});
get("bench-size").addEventListener("change",showBench);
showReward();render();showBench();
</script></body></html>
""".replace("__STYLES__", REPLAY_STYLES).replace("__DRAWING__", REPLAY_DRAWING)

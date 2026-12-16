"""Self-contained training report driven by the logged validation results."""

import csv
import json
from pathlib import Path

from .run_files import atomic_text, history_row

BASELINES = [
    ["Uniform legal", 0.5379, 0.0256],
    ["First legal", 0.6117, 0.0400],
    ["Singleton-first", 0.8764, 0.1772],
    ["Forced-move-first", 0.9716, 0.6872],
]


def generate_report(directory: Path) -> Path:
    """Cross-check logged values and embed JSON as inert, escaped script data."""
    records = [
        json.loads(line)
        for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rows = [history_row(r) for r in records]
    with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    expected = [{key: "" if v is None else str(v) for key, v in r.items()} for r in rows]
    if not rows or saved != expected:
        raise ValueError("CSV and JSONL training histories disagree")

    def read(name: str) -> dict:
        return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))

    config = read("config")
    data = {
        "name": config["name"],
        "dataset": Path(config["dataset"]).name,
        "environment": read("environment"),
        "summary": read("summary"),
        "rows": rows,
        "records": records,
        "baselines": BASELINES,
    }
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    path = directory / "training_report.html"
    atomic_text(path, HTML.replace("__REPORT_DATA__", payload))
    return path


HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PuzzlePilot AI | Supervised training</title>
<style>
:root{color-scheme:dark;--bg:#0e1118;--panel:#151b26;--line:#303949;--dim:#a4b2c7;
--text:#edf3fa;--blue:#7fb1ff;--green:#58d8b0;--orange:#fbc176;--purple:#c6a5fa}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:1320px;margin:auto;padding:44px 30px 65px} h1,h2,h3,p{margin:0}
h1{font-size:clamp(26px,4.5vw,42px);overflow-wrap:anywhere;letter-spacing:-.04em;line-height:1.2}
h2{font-size:22px;letter-spacing:-.02em} h3{font-size:16px} header p,.muted{color:var(--dim)}
header p{margin-top:10px} section{margin-top:30px}
.cards,.charts{display:grid;gap:14px;margin-top:12px}
.cards{grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}
.charts{grid-template-columns:repeat(2,minmax(0,1fr))}
.card,.chart,.panel{background:var(--panel);border:1px solid var(--line);
border-radius:12px;padding:16px;min-width:0}
.card small{color:var(--dim);display:block}.card strong{font-size:24px}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--dim);font-size:12px;margin-top:9px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.swatch{width:9px;height:9px;border-radius:100%;background:var(--color);display:inline-block}
.plot{position:relative} svg{width:100%;display:block;touch-action:pan-y}
svg text{fill:var(--dim);font-size:11px;font-family:inherit}
svg:focus-visible,select:focus-visible{outline:2px solid var(--blue);outline-offset:3px}
.tip{min-height:38px;color:var(--dim);font-size:12px;font-variant-numeric:tabular-nums}
.tip strong{color:var(--text)} .panel{margin-top:10px;overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;
white-space:nowrap;text-align:right}
th,td{padding:9px 11px;border-bottom:1px solid var(--line)}
td:first-child,th:first-child{text-align:left}
th{color:var(--dim);font-size:12px} tbody tr:last-child td{border-bottom:0}
.selection{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
select{font:inherit;background:var(--panel);border:1px solid var(--line);padding:6px;
color:var(--text);border-radius:6px} .note{padding-top:8px;color:var(--dim);font-size:13px}
@media(max-width:760px){main{padding:26px 16px 45px}.charts{grid-template-columns:1fr}}
</style>
</head>
<body>
<main>
<header><h1 id="name"></h1><p id="metadata"></p></header>
<div class="cards" id="stats"></div>
<section aria-labelledby="curves-heading">
<h2 id="curves-heading">Learning curves</h2>
<p class="note">Training predictions are measured before each mini-batch update.
Validation uses the fixed model at the end of each epoch.</p>
<div class="charts" id="charts"></div>
</section>
<section>
<h2>Validation comparison</h2>
<div class="panel" id="baselines"></div>
<p class="note">Baseline rates are the Phase 3C reference measurements.
Randomized baselines aggregate repeated trials.
The neural policy uses one greedy run per puzzle.</p>
</section>
<section>
<div class="selection"><h2>Validation breakdown</h2>
<label for="select">Checkpoint</label><select id="select"></select></div>
<div class="panel" id="sizes"></div>
<div class="panel" id="groups"></div>
<p class="note">Rates from small groups are sensitive to individual states and puzzles.
A dash indicates an empty subgroup.</p>
</section>
</main>
<script type="application/json" id="data">__REPORT_DATA__</script>
<script>
"use strict";
const d = JSON.parse(document.getElementById("data").textContent);
const byId = id => document.getElementById(id);
const append = (parent, tag, value) => {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  parent.append(node);
  return node;
};
const percent = value => value == null ? "—" : (100 * value).toFixed(2) + "%";
const number = value => value == null ? "—" : Number(value).toPrecision(5);
const summary = d.summary;
const best = summary.best_epochs;
const roles = [["Initial",0],["Best KL",best.best_kl],["Best solve",best.best_solve],
               ["Last",summary.completed_epochs]];
byId("name").textContent = d.name;
byId("metadata").textContent = [
  d.environment.model.name, "Dataset " + d.dataset, d.environment.gpu || d.environment.device
].join(" · ");
const cards = [
  ["Parameters",d.environment.trainable_parameters.toLocaleString()],
  ["Completed epochs",summary.completed_epochs],
  ["Best KL","Epoch " + best.best_kl],
  ["Best solve rate",percent(d.rows[best.best_solve].validation_solve_rate)],
  ["Training time",(summary.training_seconds / 60).toFixed(2) + " min"],
];
for (const [label,value] of cards) {
  const card = append(byId("stats"),"div"); card.className = "card";
  append(card,"small",label); append(card,"strong",value);
}
const colors = ["#7fb1ff","#58d8b0","#fbc176","#c6a5fa"];
const pair = (metric) => [["Training","training_"+metric,colors[0]],
                          ["Validation","validation_"+metric,colors[1]]];
const charts = [
  ["Cross-entropy",pair("cross_entropy"),number],
  ["KL divergence",pair("kl"),number],
  ["Top-1 action accuracy",pair("accuracy"),percent],
  ["Correct probability mass",pair("correct_mass"),percent],
  ["Complete puzzle solve rate",[["Validation","validation_solve_rate",colors[1]]],percent],
  ["Learning rate",[["Used","learning_rate",colors[0]],
                    ["Next epoch","next_learning_rate",colors[1]]],number],
  ["Gradient L2 norm before clipping",[
    ["Mean","gradient_norm",colors[0]],["Minimum","gradient_norm_min",colors[1]],
    ["Maximum","gradient_norm_max",colors[3]]],number],
  ["GPU memory (MiB)",[["Allocated","gpu_peak_allocated_mib",colors[0]],
                       ["Reserved","gpu_peak_reserved_mib",colors[1]]],number],
];
function svgElement(parent, tag, attrs, value) {
  const el = document.createElementNS("http://www.w3.org/2000/svg",tag);
  for (const [key,val] of Object.entries(attrs)) el.setAttribute(key,val);
  if (value !== undefined) el.textContent = value;
  parent.append(el);
  return el;
}
function plot([title,series,format]) {
  const box = append(byId("charts"),"article"); box.className = "chart";
  append(box,"h3",title);
  const legend = append(box,"div"); legend.className = "legend";
  for (const [label,,color] of [...series,["Best KL","",colors[2]],["Best solve","",colors[3]]]) {
    const item = append(legend,"span");
    const dot = append(item,"i"); dot.className = "swatch"; dot.style.setProperty("--color",color);
    append(item,"span",label);
  }
  const svg = svgElement(box,"svg",
    {viewBox:"0 0 560 224",tabindex:0,role:"img","aria-label":title+" over epochs"});
  const tip = append(box,"div"); tip.className = "tip"; tip.setAttribute("aria-live","polite");
  const left=60, right=543, top=15, bottom=180, last=d.rows.length-1;
  const values = series.flatMap(([,key])=>d.rows.map(row=>row[key]).filter(v=>v!=null));
  const upper=format===percent ? 1 : Math.max(1e-10,...values)*1.07;
  const x = i => left + i / Math.max(last,1) * (right-left);
  const y = v => bottom - v / upper * (bottom-top);
  for(let i=0;i<=4;i++){
    const val=upper*i/4, yy=y(val);
    svgElement(svg,"line",{x1:left,x2:right,y1:yy,y2:yy,stroke:"#303949"});
    svgElement(svg,"text",{x:left-7,y:yy+4,"text-anchor":"end"},format(val));
  }
  for(const i of new Set([0,Math.round(last/4),Math.round(last/2),Math.round(3*last/4),last])){
    svgElement(svg,"text",{x:x(i),y:199,"text-anchor":"middle"},i);
  }
  svgElement(svg,"text",{x:(left+right)/2,y:218,"text-anchor":"middle"},"Epoch");
  const markers=[[best.best_kl,colors[2],"4 3"],[best.best_solve,colors[3],"1 5"]];
  for(const [epoch,color,dash] of markers){
    svgElement(svg,"line",{x1:x(epoch),x2:x(epoch),y1:top,y2:bottom,
      stroke:color,"stroke-width":2,"stroke-dasharray":dash});
  }
  for (const [,key,color] of series){
    const points=d.rows.flatMap((row,i)=>row[key]==null?[]:[x(i)+","+y(row[key])]);
    if(points.length===1){
      const [cx,cy]=points[0].split(",");
      svgElement(svg,"circle",{cx,cy,r:3,fill:color});
    }
    svgElement(svg,"polyline",{points:points.join(" "),fill:"none",stroke:color,"stroke-width":2});
  }
  const cursor=svgElement(svg,"line",{y1:top,y2:bottom,stroke:"#dce5f6","stroke-opacity":".5"});
  let selected=last;
  const show = i => {
    selected=i;
    cursor.setAttribute("x1",x(i)); cursor.setAttribute("x2",x(i));
    tip.replaceChildren();
    append(tip,"strong","Epoch "+i);
    const details=series.map(([label,key])=>label+" "+format(d.rows[i][key]));
    if (title==="Complete puzzle solve rate") {
      const r=d.records[i].rollout.overall;
      details.push(r.solved+"/"+r.distinct_puzzles+" solved");
    }
    tip.append(document.createTextNode(" · "+details.join(" · ")));
  };
  svg.addEventListener("pointermove",e=>{
    const point=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    show(Math.max(0,Math.min(last,Math.round((point.x-left)/(right-left)*last))));
  });
  svg.addEventListener("keydown",e=>{
    if(!["ArrowLeft","ArrowRight","Home","End"].includes(e.key)) return;
    e.preventDefault();
    if(e.key==="Home") show(0);
    else if(e.key==="End") show(last);
    else show(Math.max(0,Math.min(last,selected+(e.key==="ArrowLeft"?-1:1))));
  });
  show(last);
}
charts.forEach(plot);
function table(id, headers, rows) {
  const parent=byId(id); parent.replaceChildren();
  const table=append(parent,"table");
  const header=append(append(table,"thead"),"tr");
  headers.forEach(value=>append(header,"th",value).scope="col");
  const body=append(table,"tbody");
  rows.forEach(values=>{
    const row=append(body,"tr");
    values.forEach(value=>append(row,"td",value));
  });
}
table("baselines",["Policy","Top-1 action accuracy","Complete solve rate"],[
  ...d.baselines.map(([name,acc,solve])=>[name,percent(acc),percent(solve)]),
  ...roles.map(([name,epoch])=>[
    name+" (epoch "+epoch+")",percent(d.rows[epoch].validation_accuracy),
    percent(d.rows[epoch].validation_solve_rate)
  ])
]);
const select=byId("select");
roles.forEach(([name,epoch])=>append(select,"option",name+" (epoch "+epoch+")").value=epoch);
select.selectedIndex=2;
function breakdown(){
  const r=d.records[Number(select.value)];
  table("sizes",["Board size","States","Top-1","Correct mass","Solved","Solve rate"],
    Object.entries(r.rollout.by_size).map(([size,rollout])=>{
      const m=r.validation["size_"+size];
      return [size+" × "+size,m.samples,percent(m.top1_accuracy),percent(m.correct_mass),
              rollout.solved+"/"+rollout.distinct_puzzles,percent(rollout.solve_rate)];
    }));
  const labels={all:"All states",mixed_choice:"Mixed-choice",empty:"Empty board",
                no_singleton:"No singleton move",no_forced:"No forced move"};
  table("groups",["State group","States","Top-1","Top-3","Correct mass"],
    Object.entries(r.validation).filter(([key])=>key in labels || key.startsWith("depth_"))
      .map(([key,m])=>[labels[key] || "Depth "+key.slice(6),m.samples,percent(m.top1_accuracy),
                       percent(m.top3_accuracy),percent(m.correct_mass)]));
}
select.addEventListener("change",breakdown);
breakdown();
</script>
</body>
</html>
"""

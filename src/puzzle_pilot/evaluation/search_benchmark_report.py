"""Render offline search results and limited step-by-step development traces."""

import csv
import json

from puzzle_pilot.training.run_files import atomic_text

from .search_benchmark import latency


def verify_report_rows(path, summary):
    """Reconcile the dashboard counts against the per-attempt artifact."""
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(mode, name) for mode, strategies in summary.items() for name in strategies}
    if expected != {(r["mode"], r["strategy"]) for r in rows}:
        raise ValueError("Report strategy inventory differs")
    for mode, name in expected:
        group = [r for r in rows if (r["mode"], r["strategy"]) == (mode, name)]
        s = summary[mode][name]
        if (
            len({r["puzzle"] for r in group}) != len(group)
            or len(group) != s["attempted"]
            or sum(r["verified"] == "True" for r in group) != s["solved"]
            or sum(int(r["expanded"]) for r in group) != s["totals"]["expanded"]
            or latency([float(r["latency_ms"]) for r in group]) != s["latency"]
        ):
            raise ValueError("Report does not match per-attempt solution or effort counts")


def make_report(
    directory, development, independent, candidate, resources, intervals, traces, large
):
    for name, summary in (("development", development), ("independent", independent)):
        verify_report_rows(directory / f"{name}_results.csv", summary)
    data = dict(
        development=development,
        independent=independent,
        candidate=candidate,
        resources=resources,
        intervals=intervals,
        traces=traces,
        larger=large,
    )
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    atomic_text(directory / "search_benchmark.html", HTML.replace("__DATA__", payload))


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>PuzzlePilot search benchmark</title>
<style>
:root{color-scheme:dark;font:16px system-ui;background:#111922;color:#f2f4f5}
body{margin:0 auto;max-width:1180px;padding:2rem} h1,h2{font-weight:600}
p{line-height:1.6;color:#c6d3db} section{margin:2rem 0}
label,button,select{font:inherit;margin-right:.65rem} button,select{padding:.35rem .65rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.55rem;border-bottom:1px solid #354756}
thead button{border:0;background:none;color:#fff;cursor:pointer;padding:0}
.bar{width:var(--width);background:#47a29a;height:.55rem;border-radius:.35rem;min-width:2px}
.scroller{overflow:auto}.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:1rem}
figure,article{margin:0;background:#192632;padding:1rem;border-radius:.6rem}
figcaption{margin-top:.4rem;color:#c6d3db}svg{width:100%}
.charts svg{min-height:210px}.board{display:grid;max-width:420px;margin:1rem 0}
.cell{aspect-ratio:1;display:grid;place-items:center;font-size:clamp(1rem,4vw,2rem);color:#141c28}
.cell.active{outline:3px solid #fff;outline-offset:-3px}.cell.wrong{outline-color:#c23944}
pre{white-space:pre-wrap}details{margin:.8rem 0} .muted{color:#aebfc9}
</style>
<h1>PuzzlePilot search benchmark</h1>
<p id="overview"></p>
<section>
<h2>Strategy comparison</h2>
<label>Evaluation <select id="view">
<option value="development.cpu">Development · practical CPU</option>
<option value="development.count">Development · deterministic work caps</option>
<option value="independent.cpu">Independent · practical CPU</option></select></label>
<label>Board size <select id="size"><option value="all">All sizes</option>
<option>4</option><option>5</option><option>6</option><option>7</option><option>8</option></select></label>
<div class="scroller"><table id="comparison"></table></div>
</section>
<section class="charts">
<figure><div id="solve"></div><figcaption>Verified solve rate · 0–100%</figcaption></figure>
<figure><div id="latency"></div>
<figcaption>P95 latency · log scale in milliseconds</figcaption></figure>
<figure><div id="effort"></div>
<figcaption>Mean expanded nodes per attempt · all sizes</figcaption></figure>
<figure><div id="scatter"></div>
<figcaption>Reliability versus P95 latency · log latency axis</figcaption></figure>
</section>
<section>
<h2>Neural guidance and fallback</h2>
<p id="fallback"></p>
<div class="scroller"><table id="paired"></table></div>
</section>
<section>
<h2>Cache and device measurements</h2>
<div class="scroller"><table id="device"></table></div>
<p id="cold"></p>
<div class="scroller"><table id="cold-table"></table></div>
<details><summary>Cache on and off by strategy and size</summary>
<div class="scroller"><table id="cache"></table></div></details>
</section>
<section>
<h2>Development search replay</h2>
<label>Puzzle and strategy <select id="puzzle"></select></label>
<div class="board" id="board" role="img"></div>
<button id="back">Previous</button><button id="next">Next</button>
<button id="last">Final solution</button>
<input id="step" type="range" min="0" value="0" aria-label="Search step">
<p id="event" aria-live="polite"></p><pre id="ranking"></pre>
</section>
<details><summary>Exploratory 9×9 and 10×10 generation</summary><pre id="larger"></pre></details>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const byId = id => document.getElementById(id);
const d = JSON.parse(byId("data").textContent);
const fmt = (x, digits=2) => x == null ? "—" : Number(x).toFixed(digits);
const pct = x => fmt(100*x, 1) + "%";
const colors = ["#a7d5cd","#f1c389","#a8bcf0","#eab3b7","#c5d8a0","#e4c2ed","#8ecce4","#e4e1a4"];
const show = (id, text) => { byId(id).textContent = text; };
function cell(row, tag, value) {
  const el = document.createElement(tag);
  el.textContent = value;
  row.append(el);
  return el;
}
function table(id, columns, rows, sort) {
  const host = byId(id);
  const heading = document.createElement("thead");
  const labels = heading.insertRow();
  columns.forEach((title, i) => {
    const header = cell(labels, "th", sort ? "" : title);
    if (sort) {
      const button = cell(header, "button", title);
      button.onclick = () => sort(i);
    }
  });
  const body = document.createElement("tbody");
  rows.forEach(values => {
    const row = body.insertRow();
    values.forEach(value => cell(row, "td", value));
  });
  host.replaceChildren(heading, body);
}
function bars(id, rows, val, max, transform, label) {
  const host = byId(id);
  host.replaceChildren();
  rows.forEach(([name, s, all]) => {
    const line = document.createElement("div");
    line.textContent = name + " · " + label(val(s, all));
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.setProperty("--width", (100*transform(val(s, all))/max) + "%");
    host.append(line, bar);
  });
}
const log = x => Math.log10(1+x);
function scatter(rows) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 320 220");
  const ceiling = Math.max(...rows.map(([,s]) => log(s.latency.p95_ms)));
  function draw(tag, attrs) {
    const item = document.createElementNS(svg.namespaceURI, tag);
    Object.entries(attrs).forEach(([k,v]) => item.setAttribute(k,v));
    svg.append(item);
    return item;
  }
  draw("path", {d:"M34 20V190H302",stroke:"#9fb3bf",fill:"none"});
  draw("text", {x:0,y:24,fill:"#fff","font-size":11}).textContent="100%";
  draw("text", {x:2,y:192,fill:"#fff","font-size":11}).textContent="0%";
  draw("text", {x:220,y:210,fill:"#fff","font-size":11}).textContent=fmt(10**ceiling-1)+" ms";
  rows.forEach(([name,s],i) => {
    const marker = draw("circle", {
      cx: 34+264*log(s.latency.p95_ms)/ceiling,cy:190-170*s.solve_rate,
      r: 6,fill:colors[i%colors.length],tabindex:0
    });
    const title = document.createElementNS(svg.namespaceURI,"title");
    title.textContent = name + " · " + pct(s.solve_rate) + " · " + fmt(s.latency.p95_ms) + " ms";
    marker.append(title);
  });
  byId("scatter").replaceChildren(svg);
}
let sortIndex = 0, descending = false;
function render() {
  const [stage, mode] = byId("view").value.split(".");
  const size = byId("size").value;
  const rows = Object.entries(d[stage][mode]).map(([name, all]) =>
    [name, size === "all" ? all : all.per_size[size], all]);
  const values = rows.map(([name,s,all]) => [
    name, s.solved+"/"+s.attempted, 100*s.solve_rate, s.latency.median_ms, s.latency.p95_ms,
    all.totals.expanded/all.attempted, all.totals.backtracks/all.attempted,
    all.ranking_ms/all.attempted
  ]);
  values.sort((a,b) => (descending ? -1:1) * (sortIndex === 0
    ? a[0].localeCompare(b[0]) : parseFloat(a[sortIndex])-parseFloat(b[sortIndex])));
  table("comparison", ["Strategy","Solved","Rate %","Median ms","P95 ms","Nodes / puzzle¹",
    "Backtracks / puzzle¹","Ranking ms / puzzle¹"],
    values.map(row => row.map((v,i) => i<2 ? v : fmt(v))), i => {
      descending = i === sortIndex && !descending;
      sortIndex = i;
      render();
    });
  bars("solve", rows, s => s.solve_rate, 1, x => x, pct);
  const latencyCeiling = Math.max(...rows.map(([,s]) => log(s.latency.p95_ms)));
  bars("latency", rows, s => s.latency.p95_ms, latencyCeiling,
    log, x => fmt(x)+" ms");
  const work = (_s,all) => all.totals.expanded/all.attempted;
  bars("effort", rows, work, Math.max(...rows.map(([,s,a]) => work(s,a))), x => x, x => fmt(x));
  scatter(rows);
  const all = d[stage].cpu["neural then classical"];
  show("fallback", "¹ Effort columns use all sizes. "+stage+" cascade · "+all.neural_solved+
    " neural solves, "+all.fallback_invoked+" fallback calls, "+all.fallback_recovered+
    " recoveries, "+fmt(all.total_attempt_seconds)+" s total attempt time.");
  const metrics = stage === "development" ? d.intervals.development[mode] : d.intervals.independent;
  const ci = (m,scale) => fmt(scale*m.estimate)+" ["+m.ci95.map(x => fmt(scale*x)).join(", ")+"]";
  table("paired", ["Paired mean difference (95% interval)","Solve pp","Latency ms","Expanded",
      "Backtracks","Ranking ms"],
    Object.entries(metrics).map(([name,m]) => [name,ci(m.verified,100),ci(m.latency_ms,1),
      ci(m.expanded,1),ci(m.backtracks,1),ci(m.ranking_ms,1)]));
}
const best = d.candidate.selection.D.strategy;
const neural = d.candidate.selection.C.strategy;
const bounded = d.candidate.selection.B.strategy;
const independent = d.independent.cpu[best];
show("overview", best+" was selected for deployment. It solved "+independent.solved+
  " of "+independent.attempted+" independent puzzles, with "+fmt(independent.latency.p95_ms)+
  " ms P95 CPU latency. "+neural+" led complete neural search. "+bounded+
  " was selected for the optional neural-first cascade.");
table("device", ["Device","Actor","Size","Batch","First call ms","Warm median ms","Warm P95 ms",
  "Warm ms / state","CUDA peak MiB"],
  d.resources.inference.map(r => [r.device,r.model,r.size,r.batch,fmt(r.first_call_ms),
    fmt(r.median_ms),fmt(r.p95_ms),fmt(r.median_ms_per_state),fmt(r.allocated_mib)]));
show("cold",d.resources.cold_definition);
table("cold-table", ["Device","Actor","Fresh-process first rank · median ms","Samples ms"],
  d.resources.cold_inference.map(r => [r.device,r.model,fmt(r.median_ms),
    r.samples_ms.map(x=>fmt(x)).join(", ")]));
table("cache", ["Strategy","Size","On median ms","Off median ms","Hits","Misses"],
  d.resources.cache.map(r => [r.strategy,r.size,fmt(r.on.latency.median_ms),
    fmt(r.off.latency.median_ms),r.on.totals.cache_hits,r.on.totals.cache_misses]));
show("larger",d.larger.map(g => g.size+"×"+g.size+" · "+g.generation.accepted+"/"+g.requested+
  " accepted from "+g.generation.attempts+" attempts ("+g.stop+")").join("\n"));
const selector = byId("puzzle");
d.traces.forEach((r,i) => selector.add(new Option(r.size+"×"+r.size+" · "+r.strategy,i)));
let step = 0;
function replay() {
  const t = d.traces[Number(selector.value)];
  const slider = byId("step");
  slider.max = t.events.length-1;
  slider.value = step;
  const e = t.events[step];
  const board = byId("board");
  board.style.gridTemplateColumns = "repeat("+t.size+", 1fr)";
  board.setAttribute("aria-label", "Queen positions: "+e.path.join(", "));
  board.replaceChildren();
  t.regions.flat().forEach((color,i) => {
    const square = cell(board,"span",e.path.includes(i) ? "♛" : "");
    square.className = "cell";
    square.style.background = colors[color%colors.length];
    if (e.path.at(-1) === i) {
      square.classList.add("active");
      if (e.kind === "backtrack" || e.kind === "reject") square.classList.add("wrong");
    }
  });
  const prior = t.events.slice(0,step+1);
  show("event",(step+1)+"/"+t.events.length+" · "+e.kind+" "+e.reason+
    " · "+prior.filter(x => x.kind==="expand").length+" expanded · "+
    prior.filter(x => x.kind==="backtrack").length+" backtracks");
  show("ranking",e.ranking.slice(0,12).map(r =>
    "("+Math.floor(r.action/t.size)+", "+r.action%t.size+")  "+pct(r.probability)).join("\n"));
  byId("back").disabled = step === 0;
  byId("next").disabled = step === t.events.length-1;
}
selector.onchange = () => { step=0; replay(); };
byId("back").onclick = () => { step--; replay(); };
byId("next").onclick = () => { step++; replay(); };
byId("last").onclick = () => { step=Number(byId("step").max); replay(); };
byId("step").oninput = event => { step=Number(event.target.value); replay(); };
byId("view").onchange = byId("size").onchange = render;
render();
replay();
</script>
</html>
"""

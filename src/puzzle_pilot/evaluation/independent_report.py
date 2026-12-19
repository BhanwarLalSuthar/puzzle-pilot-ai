"""Build and audit a self-contained comparison from archived predictions."""

import json
from collections import Counter
from html import escape
from time import time

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.training.run_files import atomic_text, write_json

from .independent import EXPORT, OUT, ROOT, protected, require
from .independent_analysis import subsets
from .replay_dashboard import REPLAY_DRAWING, REPLAY_STYLES

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Independent evaluation · PuzzlePilot</title><style>STYLE
pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;color:var(--cyan)}
details{margin:16px 0}h2{margin-top:22px}strong{color:var(--cyan)}</style><main>
<small>PUZZLEPILOT / 07G &nbsp; • &nbsp; INDEPENDENT TEST / v1.1</small>
<h1>Frozen policy evaluation</h1>
<section class=card>LEAD</section>
<h2>Autonomous completion</h2>
<p>Wilson intervals for greedy rates. Differences in percentage points vs V2-D use
10,000 paired puzzle draws stratified by size. W/L/T counts puzzles.
MC SE is conditional sampling error in points. Only overall RL-P2 greedy is primary.</p>
<p>Large covers sizes 7 and 8. Zero and low mean zero and at most one singleton.
High means at least 55 solver nodes.</p>
TABLES
<h2>Paired greedy outcomes</h2>MATRIX
<h2>Replay the same puzzle</h2>
<div class=controls><select id=size aria-label="Size"></select>
<select id=outcome aria-label="Outcome"></select><select id=puzzle aria-label="Puzzle"></select>
<button id=back>Back</button><button id=play>Play</button><button id=next>Next</button>
<label><input type=checkbox checked id=heat>Probabilities</label><span id=step></span></div>
<div class=charts><div class=panel><h3>V2-D</h3><svg class=board viewBox="0 0 430 430"></svg>
<p id=left></p></div><div class=panel><h3>RL-P2</h3>
<svg class=board viewBox="0 0 430 430"></svg><p id=right></p></div></div>
<p class=help>Blue outlines the next choice. Coral marks the first error.
The shorter trajectory stays at its final position.</p>
<h2>First incorrect greedy placement</h2>
<p>Means across failed episodes. Depth counts prior placements. Rank starts at one.
Forced and singleton columns show fractions with an available move.</p>ERRORS
<h2>Sampled solution states</h2>
<p>One state per nonterminal depth. Top-k means any correct hit.
Agreement is a fraction. KL uses V2-D as reference. Entropy and KL are in nats.</p>STATES
<h2>Development hardware measurements</h2>
<p>Median / P95 milliseconds. Episode uses batch one. Forward throughput in boards/s.
Peak CUDA allocation and reservation in MiB.</p>HARDWARE
<details><summary>Frozen protocol and checkpoint identities</summary><pre>PLAN</pre></details>
</main><script>
const pairs=DATA, $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(2)+'%';
function svg(parent,name,attrs,text){
 const el=document.createElementNS("http://www.w3.org/2000/svg",name);
 for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
 if(text!=null)el.textContent=text; parent.append(el);return el;
}
DRAW
let index=0,timer=null,limit=0;
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}
function show(){
 const pair=pairs[$('puzzle').value];
 limit=0;
 document.querySelectorAll('.board').forEach((board,i)=>{
   board.replaceChildren(); const t=pair?.[i?'RL-P2':'V2-D'],label=$(i?'right':'left');
   if(!t){label.textContent='No matching puzzle';return}
   limit=Math.max(limit,t.steps.length-1);
   const j=Math.min(index,t.steps.length-1),s=t.steps[j];
   drawReplayBoard(board,t,j,{highlight:true,heat:$('heat').checked,legal:true});
   label.textContent=s.status+' · '+coordinate(s.selected,t.size)+
    (t.first_error&&j>=t.first_error.depth?' · first error at depth '+t.first_error.depth:'');
 });
 $('step').textContent=index+' / '+limit;
 $('back').disabled=!index;$('next').disabled=index>=limit;$('play').disabled=!limit;
 if(index>=limit)stop();
}
function reset(){stop();index=0;show()}
function filter(){
 $('puzzle').replaceChildren();
 for(const [k,t] of Object.entries(pairs)){
   if($('size').value&&+$('size').value!==t['V2-D'].size)continue;
   if($('outcome').value&&$('outcome').value!==t.category)continue;
   $('puzzle').add(new Option(t['V2-D'].size+'× · '+k.slice(0,8)+' · '+t.category,k));
 }reset();
}
for(const [id,values] of [['size',[4,5,6,7,8]],['outcome',new Set(
 Object.values(pairs).map(t=>t.category))]]){
 $(id).add(new Option('All '+id+'s',''));
 for(const v of values)$(id).add(new Option(v,v));$(id).onchange=filter;
}
$('puzzle').onchange=reset;$('heat').onchange=show;
$('next').onclick=()=>{stop();index++;show()};$('back').onclick=()=>{stop();index--;show()};
$('play').onclick=()=>{
 if(timer)return stop();if(index===limit)reset();
 $('play').textContent='Pause';timer=setInterval(()=>{index++;show()},850);
};filter();
</script>"""


def table(rows):
    def cell(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        if isinstance(v, dict):
            return f"{v['median_ms']:.3f} / {v['p95_ms']:.3f}"
        return escape(str(v)) if v is not None else "—"

    heads = "".join(f"<th>{escape(k)}</th>" for k in rows[0])
    body = "".join(
        "<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r.values()) + "</tr>" for r in rows
    )
    return f'<div class="data-table"><table><tr>{heads}</tr>{body}</table></div>'


def interval(v):
    return " – ".join(f"{100 * x:.2f}" for x in v) if v else "—"


def report():
    result = read_json(OUT / "comparison.json")
    pairs = read_json(OUT / "replays.json")
    plan = read_json(OUT / "evaluation_protocol.json")
    groups = subsets(
        {r["fingerprint"]: r for r in read_json(ROOT / "audit.json")}, plan["threshold"]
    )
    require(Counter(t["category"] for t in pairs.values()) == result["matrix"], "Matrix")
    diffs = {(r["model"], r["mode"], r["group"]): r for r in read_json(OUT / "uncertainty.json")}
    tables = ""
    for g, sizes in groups.items():
        rows = []
        for r in result["summary"]:
            if r["group"] != g:
                continue
            name, mode = r["model"], r["mode"]
            data = read_json(OUT / f"{name}-{mode}.json")
            wins = sum(len(t) == n for k, n in sizes.items() for t in data[k])
            require(
                wins == r["solves"] and sum(len(data[k]) for k in sizes) == r["trials"], "Counts"
            )
            if g == "all" and mode == "greedy" and name in ("RL-P2", "V2-D"):
                for k, actions in data.items():
                    require(
                        actions[0]
                        == [
                            [s["selected"], s["probabilities"]]
                            for s in pairs[k][name]["steps"][:-1]
                        ],
                        "Replay",
                    )
            d = diffs.get((name, mode, g))
            rows.append(
                dict(
                    policy=name,
                    mode=mode,
                    solves=f"{wins}/{r['trials']}",
                    percent=100 * r["rate"],
                    Wilson=interval(r["wilson"]),
                    macro_pct=100 * r["macro"],
                    delta=100 * d["estimate"] if d else None,
                    paired95=interval(d["ci95"]) if d else None,
                    WLT=f"{d['primary_favored']}/{d['comparison_favored']}/{d['equal']}"
                    if d
                    else None,
                    MC_SE=100 * r["mc_se"] if r["mc_se"] else None,
                    length=r["mean_length"],
                    reward=r["mean_return"],
                    dead=r["dead_ends"],
                    invalid=r["invalid"],
                )
            )
        tables += (
            table(rows)
            if g == "all"
            else f"<details><summary>Exploratory · {g} · {len(sizes)} puzzles</summary>"
            f"{table(rows)}</details>"
        )
    lead = "Keep V2-D for greedy deployment. RL-P2 minus V2-D"
    for mode in ("greedy", "sampled"):
        d = diffs["RL-P2", mode, "all"]
        lead += f" · <strong>{mode} {100 * d['estimate']:+.2f} pp</strong>"
        lead += f" (95% CI {interval(d['ci95'])})"
    lead += ". Greedy evidence is inconclusive. Sampling improved for this frozen seed."
    resources = read_json(OUT / "resources.json")
    require(len(resources) == 54, "Hardware coverage")
    page = PAGE
    for key, value in dict(
        STYLE=REPLAY_STYLES,
        LEAD=lead,
        TABLES=tables,
        MATRIX=table([result["matrix"]]),
        ERRORS=table([dict(model=k, **v) for k, v in result["failures"].items()]),
        STATES=table(result["states"]),
        HARDWARE=table(
            [{"model": r["model"], **r, "episode": r.get("episode")} for r in resources]
        ),
        DRAW=REPLAY_DRAWING,
        PLAN=escape(json.dumps(plan, indent=2)),
        DATA=json.dumps(pairs, separators=(",", ":")),
    ).items():
        page = page.replace(key, value, 1)
    atomic_text(OUT / "final_rl_evaluation.html", page)


def verify():
    plan = read_json(OUT / "evaluation_protocol.json")
    require(
        sha256_file(OUT / "protected.json") == plan["protected"]
        and protected() == read_json(OUT / "protected.json"),
        "Historical change",
    )
    require(all(sha256_file(EXPORT / f) == h for f, h in plan["export"].items()), "Export drift")
    paths = [p for p in OUT.iterdir() if p.name != "integrity.json"]
    write_json(
        OUT / "integrity.json",
        dict(
            elapsed_seconds=(
                read_json(OUT / "integrity.json")["elapsed_seconds"]
                if (OUT / "integrity.json").exists()
                else time() - plan["start"]
            ),
            verified_at=time(),
            protected_unchanged=True,
            hashes={p.name: sha256_file(p) for p in paths},
        ),
    )


if __name__ == "__main__":
    report()
    verify()

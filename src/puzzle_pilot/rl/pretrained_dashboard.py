"""Standalone development dashboard with paired, recorded greedy trajectories."""

import json

from puzzle_pilot.data.storage import read_json

from .ppo_report import STYLE, chart, table
from .pretrained_report import ARMS, EVALUATIONS, ROOT, SEEDS
from .puzzle_source import SIZES, PuzzleSource


def examples(arm: str) -> list:
    folder = ROOT / arm / "42"
    start, end = [
        read_json(folder / f"validation-{c}.json")["greedy"]["samples"] for c in ("00", "60")
    ]
    found = {}
    for n in reversed(SIZES):
        source = PuzzleSource.from_dataset(n, "validation")
        original, trained = [v[str(n)]["None"]["outcomes"] for v in (start, end)]
        for a, b in zip(original, trained, strict=True):
            index = a["puzzle_index"]
            if index != b["puzzle_index"]:
                raise ValueError("Unpaired replay")
            pair = (a["end_reason"], b["end_reason"])
            if pair in found:
                continue
            board = source.empty_board(index)
            for row in (a, b):
                replay = board.copy()
                for action in row["actions"]:
                    replay.place_queen(*divmod(action, n))
                if replay.is_solved() != (row["end_reason"] == "solved"):
                    raise ValueError("Replay mismatch")
            found[pair] = dict(
                title=f"Puzzle {index} / V2-D {pair[0]} / {arm} {pair[1]}",
                regions=board.regions.tolist(),
                moves=[a["actions"], b["actions"]],
            )
    return list(found.values())


PLAYER = """
<section><h2>Matched greedy replays</h2>
<p>V2-D on the left and the selected seed 42 policy on the right.
Numbers show placement order. Drag to compare the same step.</p>
<select id="case"></select><input type="range" min="0" value="0" id="step">
<output id="count"></output><div style="display:flex;gap:4%" id="boards"></div></section>
<script>
const examples=REPLAYS, pick=document.querySelector('#case'),
 slider=document.querySelector('#step');
examples.forEach((e,i)=>pick.add(new Option(e.title,i)));
function draw(){
 const e=examples[pick.value], n=e.regions.length;
 slider.max=Math.max(...e.moves.map(m=>m.length));
 document.querySelector('#count').textContent='Step '+slider.value;
 document.querySelector('#boards').innerHTML=e.moves.map(m=>{
 const a=m.slice(0,+slider.value);
 return '<div style="display:grid;width:45%;grid-template-columns:repeat('+n+',1fr)">'+
 e.regions.flat().map((v,i)=>'<b style="display:grid;place-items:center;aspect-ratio:1;'+
 'border:1px solid white;background:hsl('+v*137+' 60% 80%)">'+
 (a.includes(i)?a.indexOf(i)+1:'')+'</b>').join('')+'</div>';
 }).join('');
}
pick.onchange=()=>{slider.value=0;draw()};slider.oninput=draw;draw();
</script>"""


def details(name: str, run: dict) -> str:
    v = run["scores"]["60"]
    sections = [f"<details><summary>{name} / validation, drift and diagnostics</summary>"]
    rows = []
    for cycle, item in run["scores"].items():
        g = item["greedy"]["summary"]
        a = item["actions"]
        rows.append(
            [
                cycle,
                g["solved"],
                g["macro_rate"],
                g["mean_length"],
                g["dead_end_rate"],
                g["invalid_action_rate"],
                a["agreement"],
                a["reference_to_current"],
                *item["relative"].values(),
            ]
        )
    sections.append(
        table(
            "Greedy validation and relative L2 change",
            "Cycle|Solved|Macro|Moves|Dead end|Invalid|Agree|KL|" + "|".join(v["relative"]),
            rows,
        )
    )
    sections.append(
        table(
            "Final validation actions",
            "Slice|N|Top 1|Top 3|Correct mass|Invalid",
            [
                [
                    k,
                    a["samples"],
                    a["top1_accuracy"],
                    a["top3_accuracy"],
                    a["correct_mass"],
                    a["invalid_action_rate"],
                ]
                for k, a in v["actions"]["groups"].items()
            ],
        )
    )
    sections.append(
        table(
            "Completed returns by size and depth",
            "Size|Depth|States|MSE|MAE|Bias|EV|Constant|Train MSE",
            [
                [
                    n,
                    d,
                    m["n"],
                    m["mse"],
                    m["mae"],
                    m["bias"],
                    m["ev"],
                    m["constant_mse"],
                    m["train_mse"],
                ]
                for n, group in v["critic"]["sizes"].items()
                for d, m in {"all": group, **group["depth"]}.items()
            ],
        )
    )
    return "".join(sections) + "</details>"


def render(result: dict) -> str:
    runs = result["runs"]
    arm = result["candidate"]["condition"]
    parts = [
        f"""<!doctype html><meta charset="utf-8"><title>PuzzlePilot / Phase 7F</title>
    <style>{STYLE}select,input{{max-width:100%;padding:8px;margin-bottom:18px}}
    summary{{padding:12px;background:#eff6f5;margin:4px}}</style><main>
    <header><small>PUZZLEPILOT / PHASE 7F / DEVELOPMENT VALIDATION</small>
    <h1>Does PPO retain supervised puzzle solving?</h1>
    <p>Final budget of 122,880 transitions per run. <b>{arm} seed 42</b> represents RL.
    Selection ranks the conditions at cycle 60. V2-D remains the supervised benchmark.</p></header>
    <section><h2>Completion by board size</h2>
    <p>Rates are fractions. Each row averages three training seeds where applicable.
    Greedy uses 500 puzzles and sampling uses three draws per puzzle.
    Scratch training also used a different learning rate and optimizer grouping.</p>"""
    ]
    parts.append(
        table(
            "Final rates",
            "Policy|Mode|Mean|Seed SD|Macro|4|5|6|7|8|7 + 8",
            [
                [
                    name,
                    mode,
                    m["overall"]["mean"],
                    m["overall"]["sd"],
                    m["macro"]["mean"],
                    *[m[str(n)]["mean"] for n in SIZES],
                    m["large"]["mean"],
                ]
                for name, data in result["performance"].items()
                for mode, m in data.items()
            ],
        )
    )
    parts.append(
        table(
            "Paired differences in percentage points / 95% intervals",
            "Contrast|Mode|Delta|Low|High|7 + 8|W|L|T",
            [
                [
                    k,
                    mode,
                    *[100 * r["overall"][x] for x in ("mean", "low", "high")],
                    100 * r["large"]["mean"],
                    *r["pairs"].values(),
                ]
                for k, data in result["comparisons"].items()
                for mode, r in data.items()
            ],
        )
    )
    parts.append("""<p>10,000 paired puzzle resamples within size preserve all seeds.
    W/L/T counts 1,500 paired seed and puzzle outcomes. Stochastic comparisons
    average the three evaluation seeds first.</p></section><div class="grid">""")
    for a in ARMS:
        lines = {
            str(seed): [
                runs[f"{a}/{seed}"]["scores"][str(c)]["greedy"]["summary"]["solved"]
                for c in EVALUATIONS
            ]
            for seed in SEEDS
        }
        parts.append(
            chart(a + " / greedy solves", list(EVALUATIONS), lines | {"V2-D": [360] * 7}, "Cycle")
        )
    parts.append("</div><section><h2>Retention and critic learning</h2>")
    rows = []
    for name, run in runs.items():
        for c in ("0", "60"):
            if c == "0" and name != "RL-P1/42":
                continue
            v = run["scores"][c]
            m = v["critic"]["overall"]
            rows.append(
                [
                    name if c == "60" else "Initial",
                    v["greedy"]["summary"]["solved"],
                    v["stochastic"]["summary"]["solved"],
                    v["legacy"]["summary"]["solved"],
                    v["actions"]["agreement"],
                    v["actions"]["reference_to_current"],
                    m["mse"],
                    m["ev"],
                    m["constant_mse"],
                    m["train_mse"],
                ]
            )
    parts.append(
        table(
            "Endpoint diagnostics",
            "Run|/500|/1500|Legacy /50|Agree|KL|MSE|EV|Constant|Train MSE",
            rows,
        )
    )
    parts.append("""<p>Agreement and KL(V2-D || current) use 6,000 fixed states.
    Critic errors use independent completed episodes. Constant reports the diagnostic
    mean predictor MSE. Train MSE uses mean training return. Blank estimates indicate
    zero return variance. Open a run for details.</p>""")
    parts.extend(details(k, v) for k, v in runs.items())
    parts.append("</section><section><h2>Optimization budget</h2>")
    parts.append(
        table(
            "Cycle limits and resources",
            "Run|Stops /60|Steps|Collect s|Optimize s|Run s|Peak MiB|Reserved MiB",
            [
                [
                    k,
                    *[
                        r[x]
                        for x in (
                            "stops",
                            "updates",
                            "collection",
                            "optimization",
                            "seconds",
                            "peak",
                            "reserved",
                        )
                    ],
                ]
                for k, r in runs.items()
            ],
        )
    )
    parts.append(
        table(
            "Actual Adam steps",
            "Arm|Cycles|Stops|Steps|Steps per cycle (steps x frequency)",
            [
                [
                    a,
                    b["cycles"],
                    b["stops"],
                    b["updates"],
                    ", ".join(f"{k} x {v}" for k, v in b["histogram"].items()),
                ]
                for a, b in result["budgets"].items()
            ],
        )
    )
    parts.append("</section>" + PLAYER.replace("REPLAYS", json.dumps(examples(arm))) + "</main>")
    return "".join(parts)

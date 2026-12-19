"""Standalone Phase 7D report generated from checked, local observations."""

import json
from html import escape
from pathlib import Path

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.training.run_files import atomic_text

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#163248;
font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:24px}
header,section,figure{background:white;border-radius:14px;padding:24px;margin:0 0 18px}
header{background:#102f42;color:white}header small{color:#82dfcc;letter-spacing:.14em}
h1,h2,h3{line-height:1.2;margin:8px 0 16px}h1{font-size:clamp(28px,4vw,48px)}
p{max-width:90ch}strong{color:#a23b28}header b{color:#82dfcc}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:18px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{padding:9px;text-align:right;border-bottom:1px solid #e3ebef;font-size:14px}
th:first-child,td:first-child{text-align:left}th{background:#e9f1f5}
caption{text-align:left;font-weight:600;margin:10px 0}
svg{width:100%;height:auto}svg text{fill:#345268;font-size:12px}pre{white-space:pre-wrap;
overflow-wrap:anywhere}summary{cursor:pointer}figure{break-inside:avoid}
@media print{body,main{background:white;padding:0}section{padding:8px}td,th{font-size:10px}}
"""


def table(caption: str, headings: str, rows: list) -> str:
    def cell(v):
        if v is None:
            return "—"
        return f"{v:.6g}" if isinstance(v, float) else escape(str(v))

    head = "".join(f"<th>{escape(x)}</th>" for x in headings.split("|"))
    body = "".join("<tr>" + "".join(f"<td>{cell(x)}</td>" for x in row) + "</tr>" for row in rows)
    return (
        f'<div class="scroll"><table><caption>{escape(caption)}</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def chart(title: str, x: list, series: dict, axis: str, *, ticks: list | None = None) -> str:
    """Self-contained SVG with a shared linear scale and explicit point readouts."""
    values = [v for line in series.values() for v in line]
    low, high = min(values), max(values)
    span = high - low or 1

    def px(v):
        return 65 + 400 * (v - x[0]) / (x[-1] - x[0])

    def py(v):
        return 172 - 155 * (v - low) / span

    svg = [
        f'<figure><h3>{title}</h3><svg viewBox="0 0 490 218" role="img">',
        f"<title>{title}</title>",
    ]
    for i in range(5):
        v = low + span * i / 4
        svg.append(
            f'<path d="M65 {py(v)}h400" stroke="#dce5ea"/>'
            f'<text x="58" y="{py(v) + 4}" text-anchor="end">{v:.3g}</text>'
        )
    for v in x if ticks is None else ticks:
        svg.append(f'<text x="{px(v)}" y="191" text-anchor="middle">{v:g}</text>')
    svg.append(f'<text x="265" y="214" text-anchor="middle">{axis}</text>')
    legend = []
    for color, (name, line) in zip(
        ("#00796b", "#c35032", "#5a58ae", "#936000"), series.items(), strict=False
    ):
        coords = [(px(t), py(y)) for t, y in zip(x, line, strict=True)]
        points = " ".join(f"{a},{b}" for a, b in coords)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for (a, b), v in zip(coords, line, strict=True):
            svg.append(
                f'<circle cx="{a}" cy="{b}" r="3.5" fill="{color}">'
                f"<title>{name} {v:.7g}</title></circle>"
            )
        legend.append(f'<b style="color:{color}">● {name}</b>')
    return "".join(svg) + "</svg><figcaption>" + " &nbsp; ".join(legend) + "</figcaption></figure>"


def generate_report(directory: Path) -> Path:
    math, first, smoke, critic, bench = (
        read_json(directory / f"{name}.json")
        for name in ("math", "first", "smoke", "critic", "benchmark")
    )
    cfg = first["config"]
    (row,) = first["rows"]
    rows = smoke["rows"]
    before, after = smoke["validation_before"], smoke["validation_after"]
    cases = bench["cases"]
    if (
        not math["verified"]
        or len(rows) != 5
        or len(cases) != 3
        or any(item["config"] != cfg for item in (smoke, critic, bench))
        or any(
            item["rollout_sha256"] != row["rollout_sha256"] for item in [rows[0], critic, *cases]
        )
        or any(
            a["policy_version"] != b["behavior_version"]
            for a, b in zip(rows, rows[1:], strict=False)
        )
        or [e["puzzle_index"] for e in before["episodes"]]
        != [e["puzzle_index"] for e in after["episodes"]]
    ):
        raise ValueError("Inconsistent PPO diagnostic evidence")
    last = rows[-1]
    html = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>PuzzlePilot AI · PPO diagnostics</title><style>{STYLE}</style><main>
    <header><small>PUZZLEPILOT AI / PHASE 7D / SEED {cfg["seed"]}</small>
    <h1>Bounded PPO diagnostics</h1>
    <p>Five fresh 6×6 training rollouts · <b>{last["environment_steps"]:,}</b> transitions ·
    <b>{last["total_optimizer_steps"]}</b> Adam steps</p>
    <h2>Greedy validation &nbsp; {before["solved"]}/{before["completed"]} →
    {after["solved"]}/{after["completed"]}</h2>
    The same v1.0 validation layouts were evaluated before and after. This single-seed result
    measures a diagnostic change only. The original V2-D actor remains the reference.</header>
    <section><h2>01 &nbsp; Mathematical checks passed</h2>
    Hand trajectory with γ = 1 and λ = 0.95. Both λ endpoints passed.
    The four signed clipping cases give mean policy loss {math["loss"]:.3f}.</section>
    <div class="grid">"""
    ]
    html.append(
        chart(
            "Credit along a solved trajectory",
            [1, 2, 3, 4],
            {"TD": math["deltas"], "Raw GAE": math["advantages"], "Target": math["targets"]},
            "Decision",
        )
    )
    x = [0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6]
    html.append(
        chart(
            "Clipped surrogate · ε = 0.2",
            x,
            {
                "Advantage +2": [2 * min(t, 1.2) for t in x],
                "Advantage −2": [-2 * max(t, 0.8) for t in x],
            },
            "New / behavior probability",
        )
    )
    html.append(f"""</div><section><h2>02 &nbsp; First isolated update</h2>
    <p>{row["episodes"]} completed episodes · {row["positive"]} positive and {row["negative"]}
    negative rewards · {row["solve_rate"]:.2%} solved · mean return {row["mean_return"]:.4f}.</p>
    <p>{row["optimizer_steps"]} steps. Last post-step minibatch KL
    {row["minibatches"][-1]["post_step_kl"]:.6f}. KL stopping triggered = {row["kl_stop"]}.
    The KL check uses the same minibatch immediately after each step.</p>""")
    html.append(
        table(
            "Fixed rollout, all recorded decisions",
            "Metric|Before|After",
            [
                [key, row["initial"][key], row["final"][key]]
                for key in (
                    "policy_loss",
                    "mse",
                    "total_loss",
                    "entropy",
                    "approx_kl",
                    "exact_kl",
                    "clip_fraction",
                    "ratio_min",
                    "ratio_mean",
                    "ratio_max",
                    "explained_variance",
                    "value_mean",
                    "target_mean",
                )
            ],
        )
    )
    html.append(
        table(
            "Before clipping",
            "Module|Mean gradient norm|Parameter change L2",
            [[k, row["means"]["grad_" + k], v] for k, v in row["change_l2"].items()],
        )
    )
    html.append(
        table(
            "Population statistics",
            "Advantage|Mean|SD|Min|Max",
            [
                [key, *[row[key][metric] for metric in ("mean", "std", "min", "max")]]
                for key in ("raw_advantages", "normalized_advantages")
            ],
        )
    )
    html.append('</section><div class="grid">')
    for title, keys in [
        ("Policy change in nats", {"Approximate": "approx_kl", "Exact": "exact_kl"}),
        ("Critic MSE", {"Before": "initial", "After": "final"}),
    ]:
        html.append(
            chart(
                title,
                [1, 2, 3, 4, 5],
                {
                    label: [
                        r[key]["mse"] if key in ("initial", "final") else r["final"][key]
                        for r in rows
                    ]
                    for label, key in keys.items()
                },
                "Rollout",
            )
        )
    html.append("""</div><section><h2>03 &nbsp; Five consecutive cycles</h2>
    <p>Each solve rate describes completed training episodes under stochastic collection.
    Losses are pre-step minibatch means. KL, entropy, clipping and explained variance
    use all states rescored at the end of each cycle. Times are in seconds.</p>""")
    html.append(
        table(
            "Training and timing",
            "Cycle|New version|Episodes|Solved|Return|Policy loss|"
            "Value loss|Steps|KL stop|Collect|Update",
            [
                [
                    r["cycle"],
                    r["policy_version"][:8],
                    r["episodes"],
                    f"{r['solve_rate']:.2%}",
                    r["mean_return"],
                    r["means"]["policy_loss"],
                    r["means"]["value_loss"],
                    r["optimizer_steps"],
                    r["kl_stop"],
                    r["rollout_seconds"],
                    r["update_seconds"],
                ]
                for r in rows
            ],
        )
    )
    html.append(
        table(
            "Fixed rollout scores",
            "Cycle|Initial entropy|Final entropy|Approx KL|"
            "Exact KL|Clip fraction|MSE|Explained variance",
            [
                [
                    r["cycle"],
                    r["initial"]["entropy"],
                    *[
                        r["final"][k]
                        for k in (
                            "entropy",
                            "approx_kl",
                            "exact_kl",
                            "clip_fraction",
                            "mse",
                            "explained_variance",
                        )
                    ],
                ]
                for r in rows
            ],
        )
    )
    html.append("""</section><section><h2>04 &nbsp; Shared backbone interference</h2>
    <p>Four independent copies received the same first four minibatches. Gradient norms
    and cosine use the first minibatch. The comparison uses a frozen same-device
    reference for exact KL and greedy agreement.</p>""")
    html.append(
        table(
            "Gradient paths and outcomes",
            "Objective|Backbone|Actor head|Critic head|Cosine|Exact KL|Agreement|MSE",
            [
                [
                    name,
                    *[
                        arm["history"][0][k]
                        for k in (
                            "grad_backbone",
                            "grad_actor_head",
                            "grad_critic_head",
                            "shared_cosine",
                        )
                    ],
                    arm["after"]["exact_kl"],
                    f"{arm['after']['greedy_agreement']:.2%}",
                    arm["after"]["mse"],
                ]
                for name, arm in critic["arms"].items()
            ],
        )
    )
    html.append("""<p>Training only the critic head preserved all actor logits. Shared critic
    updates moved the policy even with zero actor-head gradient. These short comparisons
    leave the choice of warm-up open.</p></section><section><h2>05 &nbsp; Performance</h2>
    One synchronized cycle per size with identical rollout digests. Early stopping changes
    the amount of work. Update includes transfer, GAE, optimization and diagnostic scoring.""")
    html.append(
        table(
            "Time in milliseconds",
            "Batch|Sync|CPU rollout|Transfer|GAE + norm|Mean step|Optimization|Update|Cycle",
            [
                [
                    case["minibatch_size"],
                    *[
                        1000 * case[k + "_seconds"]
                        for k in (
                            "sync",
                            "rollout",
                            "transfer",
                            "gae",
                            "minibatch",
                            "optimization",
                            "update",
                            "cycle",
                        )
                    ],
                ]
                for case in cases
            ],
        )
    )
    html.append(
        table(
            "Throughput and memory",
            "Batch|Steps|Transitions/s|Optimizer steps/s|Allocated MiB|Reserved MiB|Adam MiB",
            [
                [
                    case["minibatch_size"],
                    case["optimizer_steps"],
                    case["transitions_per_second"],
                    case["optimizer_steps_per_second"],
                    *[
                        case[k] / 2**20 if case[k] is not None else None
                        for k in ("peak_allocated", "peak_reserved", "adam_bytes")
                    ],
                ]
                for case in cases
            ],
        )
    )
    details = {
        k: first[k]
        for k in (
            "config",
            "gpu",
            "cpu",
            "python",
            "torch",
            "dataset",
            "source_checkpoint",
            "resume",
        )
    }
    html.append(
        "<p>Checkpoints resume at an update boundary with fresh environments.</p>"
        "<details open><summary>Configuration and provenance</summary><pre>"
        + escape(json.dumps(details, indent=2))
        + "</pre></details></section></main></html>"
    )
    path = directory / "ppo_diagnostics.html"
    atomic_text(path, "".join(html))
    return path

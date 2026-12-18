"""Paired factorial analysis from saved validation and completed diagnostic episodes."""

import csv
from io import StringIO
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.training.run_files import atomic_text, write_json

from .ppo_report import STYLE, chart, table
from .preservation_diagnostics import quality
from .stabilization import EVAL, SEEDS
from .stabilization_report import overall, paired, scores, summarize

ARMS = ("PPO-B", "PPO-D", "PPO-E", "PPO-F")


def contrasts(outcomes: dict[str, np.ndarray]) -> dict:
    """All linear combinations are formed within puzzle before resampling."""
    b, d, e, f = (outcomes[a] for a in ARMS)
    return {a + " - V2-D": paired(outcomes[a], outcomes["V2-D"]) for a in ARMS} | {
        "D - B": paired(d, b),
        "E - B": paired(e, b),
        "F - B": paired(f, b),
        "F - D - E + B": paired(f + b, d + e),
    }


def vector(v: dict, mode: str) -> np.ndarray:
    if mode != "overall":
        return scores(v, mode)
    return np.array(
        [
            float(e["end_reason"] == "solved")
            for n in sorted(v["greedy"])
            for e in sorted(v["greedy"][n], key=lambda e: e["puzzle_index"])
        ]
    )


def verify(history: dict, control: dict, start: dict) -> None:
    rows = history["rows"]
    if rows[0]["validation"] != start or rows[1]["digest"] != control["rows"][1]["digest"]:
        raise ValueError("Unmatched initialization or first rollout")
    for k in ("fit", "diagnostic"):
        if history["preliminary"][k]["digest"] != control["preliminary"][k]["digest"]:
            raise ValueError("Unmatched preliminary data")
    for i, row in enumerate(rows):
        if (
            row["cycle"] != i
            or row["environment_steps"] != 2048 * i
            or (i and row["behavior_version"] != rows[i - 1]["policy_version"])
        ):
            raise ValueError("Invalid cycle or policy chain")
        v = row["validation"]
        if list(map(int, v["stochastic"])) != list(EVAL):
            raise ValueError("Stochastic schedule mismatch")
        for size, episodes in v["greedy"].items():
            if [e["puzzle_index"] for e in episodes] != [
                e["puzzle_index"] for e in start["greedy"][size]
            ]:
                raise ValueError("Validation identities changed")
        if any(len(g) != 100 for g in v["stochastic"].values()):
            raise ValueError("Wrong number of evaluation episodes")
        scores(v, "sampled")


def metrics(history: dict, diag: dict) -> dict:
    rows = history["rows"]
    end = rows[-1]
    if diag["version"] != end["policy_version"]:
        raise ValueError("Diagnostic policy mismatch")
    q = quality(diag["episodes"])
    return dict(
        current_to_reference=diag["current_to_reference"][-1],
        behavior_to_current_approx=end["final"]["approx_kl"],
        entropy=end["final"]["entropy"],
        clip_fraction=end["final"]["clip_fraction"],
        **{k: v for k, v in end["means"].items() if k.startswith("grad")},
        **{"mc_" + k: v for k, v in q.items() if k != "depth"},
    )


def curves(history: dict, diag: dict) -> dict:
    rows = history["rows"]
    return dict(
        greedy=[r["validation"]["greedy6"]["rate"] for r in rows],
        sampled=[r["validation"]["sampled6"]["rate"] for r in rows],
        current_to_reference=diag["current_to_reference"],
        reference_to_current=[r["drift"]["kl"] for r in rows],
        agreement=[r["drift"]["agreement"] for r in rows],
        behavior_to_current_approx=[r["final"]["approx_kl"] for r in rows],
    )


def compare(root: Path) -> dict:
    protocol = read_json(root / "protocol.json")
    histories = {(a, s): read_json(root / a / str(s) / "history.json") for a in ARMS for s in SEEDS}
    start = histories["PPO-B", 42]["rows"][0]["validation"]
    runs = []
    series = {}
    depths = {}
    for (arm, seed), history in histories.items():
        verify(history, histories["PPO-B", seed], start)
        if arm != "PPO-B" and any(
            history[k] != protocol["reference_actor"]
            for k in ("reference_before", "reference_after")
        ):
            raise ValueError("Reference changed")
        folder = root / arm / str(seed)
        diag = read_json(folder / "diagnostic.json")
        run = summarize(arm, seed, history) | metrics(history, diag)
        run["reference_to_current"] = run.pop("kl")
        runs.append(run)
        series.setdefault(arm, {})[str(seed)] = curves(history, diag)
        depths.setdefault(arm, {})[str(seed)] = quality(diag["episodes"])["depth"]
    intervals = {}
    for mode in ("greedy", "sampled", "overall"):
        outcomes = {"V2-D": np.stack([vector(start, mode)] * len(SEEDS))}
        for arm in ARMS:
            outcomes[arm] = np.stack(
                [vector(histories[arm, s]["rows"][-1]["validation"], mode) for s in SEEDS]
            )
        intervals[mode] = contrasts(outcomes)
    groups = {}
    for arm in ARMS:
        rows = [r for r in runs if r["arm"] == arm]
        keys = [k for k in rows[0] if k not in ("arm", "seed", "resumed")]
        m = {k: mean(r[k] for r in rows) for k in keys}
        group = dict(
            mean=m,
            sd={k: stdev(r[k] for r in rows) for k in keys},
            regressive=m["greedy"] < protocol["regressive_below"],
        )
        group["overall_regressive"] = m["overall"] < protocol["overall_regressive_below"]
        group["eligible"] = (
            not group["regressive"]
            and not group["overall_regressive"]
            and (m["reward"] > start["sampled6"]["reward"])
        )
        groups[arm] = group
    new = [r for r in runs if r["arm"] != "PPO-B"]
    return dict(
        protocol=protocol,
        runs=runs,
        arms=groups,
        intervals=intervals,
        curves=series,
        depth=depths,
        reference=dict(
            greedy=start["greedy6"],
            sampled=start["sampled6"],
            overall=overall(start),
            critic=quality(read_json(root / "initial_diagnostic.json")),
        ),
        new_training=dict(
            seconds=sum(r["seconds"] for r in new),
            wall=sum(r["wall"] for r in new),
            peak_mib=max(r["peak_mib"] for r in new),
            steps=sum(r["steps"] for r in new),
        ),
        interrupted=[p.name for p in root.glob("*/*-interrupted-*")],
    )


def render(result: dict) -> str:
    groups = result["arms"]
    ref = result["reference"]
    runs = result["runs"]
    eligible = [a for a, g in groups.items() if g["eligible"]]
    verdict = "Eligible for review: " + ", ".join(eligible) if eligible else "Retain V2-D"
    parts = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PuzzlePilot | PPO preservation</title><style>{STYLE}</style><main>
    <header><small>PUZZLEPILOT AI / PHASE 7E.2 / DEVELOPMENT VALIDATION</small>
    <h1>{verdict}</h1><p>Three training seeds per condition. The screen requires
    at least 84% greedy on 6x6, 70% overall and a higher sampled return than V2-D.</p>
    <b>B</b> archived control &nbsp; <b>D</b> KL penalty &nbsp;
    <b>E</b> critic isolation &nbsp; <b>F</b> both</header><section>
    <h2>Final validation</h2><p>Rates are percentages. SD is across training seeds.
    Sampled results use 701 through 703. Overall covers 500 puzzles.</p>"""
    ]
    parts.append(
        table(
            "Equal weight per training seed",
            "Policy|Greedy %|SD|Sampled %|SD|Return|Overall %|SD|Greedy flag|Overall flag",
            [
                [
                    "V2-D",
                    100 * ref["greedy"]["rate"],
                    None,
                    100 * ref["sampled"]["rate"],
                    None,
                    ref["sampled"]["reward"],
                    100 * ref["overall"],
                    None,
                    False,
                    False,
                ]
            ]
            + [
                [
                    a,
                    100 * m["greedy"],
                    100 * g["sd"]["greedy"],
                    100 * m["sampled"],
                    100 * g["sd"]["sampled"],
                    m["reward"],
                    100 * m["overall"],
                    100 * g["sd"]["overall"],
                    g["regressive"],
                    g["overall_regressive"],
                ]
                for a, g in groups.items()
                for m in [g["mean"]]
            ],
        )
    )
    parts.append("</section><div class=grid>")

    titles = {
        "greedy": "Greedy solve fraction",
        "sampled": "Sampled solve fraction",
        "current_to_reference": "Fixed KL(current || V2-D)",
        "reference_to_current": "Historical KL(V2-D || current)",
        "agreement": "Greedy agreement with V2-D",
        "behavior_to_current_approx": "Approx. KL(behavior || current)",
    }
    for key, title in titles.items():
        lines = {
            a: np.mean([s[key] for s in seeds.values()], axis=0)
            for a, seeds in result["curves"].items()
        }
        parts.append(chart(title, list(range(11)), lines, "Cycle"))
    parts.append("""</div><section><h2>Paired differences</h2>
    <p>Percentage points with 95% percentile intervals from 10,000 puzzle resamples.
    Each puzzle retains all seeds. Intervals spanning zero leave the direction uncertain.
    These comparisons have no multiplicity correction.</p>""")

    for mode, intervals in result["intervals"].items():
        parts.append(
            table(
                mode.title(),
                "Contrast|Difference|Low|High",
                [[k, *[100 * x for x in v.values()]] for k, v in intervals.items()],
            )
        )
    parts.append("""</section><section><h2>Critic on independent completed episodes</h2>
    <p>Seeds 801 through 803. Each decision receives the terminal return. Bias is
    prediction minus return. Constant MSE uses the sample mean within each group.
    Mixed starts count boards with both wins and losses across the three draws.</p>""")
    keys = ["mse", "mae", "bias", "constant_mse", "ev", "mixed_starts"]
    parts.append(
        table(
            "Decision-weighted scores, averaged across training seeds",
            "Policy|MSE|MAE|Bias|Constant MSE|Explained variance|Mixed starts",
            [["Initial", *[ref["critic"][k] for k in keys]]]
            + [[a, *[g["mean"]["mc_" + k] for k in keys]] for a, g in groups.items()],
        )
    )
    parts.append(
        table(
            "Mean error by placements before the decision",
            "Policy|Depth|Decisions per seed|MSE|MAE|Bias|Constant MSE|Explained variance",
            [
                [
                    a,
                    d,
                    *[
                        mean(seed[d][k] for seed in seeds.values() if seed[d][k] is not None)
                        if any(seed[d][k] is not None for seed in seeds.values())
                        else None
                        for k in ["n", *keys[:-1]]
                    ],
                ]
                for a, seeds in result["depth"].items()
                for d in seeds["42"]
            ],
        )
    )
    parts.append("""</section><section><h2>Run ledger</h2>
    <p>Time in seconds. Joint time covers synchronization, collection and update.
    Wall time includes validation. Peak is allocated CUDA memory. Recovery resets
    environments. B times are historical.</p>""")
    parts.append(
        table(
            "Final rates and resource use",
            "Arm|Seed|Greedy %|Sampled %|Return|Overall %|Updates|Joint|Wall|Peak MiB|Resumed",
            [
                [
                    r["arm"],
                    r["seed"],
                    100 * r["greedy"],
                    100 * r["sampled"],
                    r["reward"],
                    100 * r["overall"],
                    r["steps"],
                    r["seconds"],
                    r["wall"],
                    r["peak_mib"],
                    r["resumed"],
                ]
                for r in runs
            ],
        )
    )

    parts.append(
        table(
            "Final rollout after update and mean pre-clip norms in cycle 10",
            "Arm|Seed|KL est. (behavior to current)|Entropy|Clip fraction|Joint|Trunk|Actor|Critic",
            [
                [
                    r[k]
                    for k in (
                        "arm",
                        "seed",
                        "behavior_to_current_approx",
                        "entropy",
                        "clip_fraction",
                        "gradient_norm",
                        "grad_backbone",
                        "grad_actor_head",
                        "grad_critic_head",
                    )
                ]
                for r in runs
            ],
        )
    )
    parts.append(f"<p>Excluded interrupted starts: {len(result['interrupted'])}.</p>")
    return "".join(parts) + "</section></main></html>"


def report(root: Path) -> None:
    result = compare(root)
    write_json(root / "comparison.json", result)
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(result["runs"][0]))
    writer.writeheader()
    writer.writerows(result["runs"])
    atomic_text(root / "summary.csv", stream.getvalue())
    atomic_text(root / "ppo_preservation_report.html", render(result))

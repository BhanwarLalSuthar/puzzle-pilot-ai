"""Paired validation analysis from saved outcomes only."""

import csv
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.training.run_files import atomic_text, write_json

from .ppo_report import STYLE, chart, table
from .stabilization import ARMS, CYCLES, SEEDS, protocol


def paired(left: np.ndarray, right: np.ndarray) -> dict:
    """Average within puzzle first, keeping every training and sampling seed together."""
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("Expected matched seeds by puzzle")
    delta = (left - right).mean(axis=0)
    indices = np.random.default_rng(protocol()["bootstrap_seed"]).integers(
        len(delta), size=(10000, len(delta))
    )
    lo, hi = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
    return dict(delta=float(delta.mean()), low=float(lo), high=float(hi))


def aggregate(rows: list[dict]) -> dict:
    rates = [r["greedy"] for r in rows]
    return dict(
        mean={k: mean(r[k] for r in rows) for k in rows[0] if k not in ("arm", "seed", "resumed")},
        sd={
            k: stdev(r[k] for r in rows)
            for k in ("greedy", "sampled", "overall", "reward", "kl", "mse")
        },
        worst=min(rates),
        regressive=mean(rates) < protocol()["regressive_below"],
    )


def scores(v: dict, mode: str) -> np.ndarray:
    groups = [v["greedy"]["6"]] if mode == "greedy" else list(v["stochastic"].values())
    vectors = []
    for group in groups:
        values = {e["puzzle_index"]: int(e["end_reason"] == "solved") for e in group}
        if sorted(values) != sorted(e["puzzle_index"] for e in v["greedy"]["6"]):
            raise ValueError("Mismatched puzzle identities")
        vectors.append([values[k] for k in sorted(values)])
    return np.mean(vectors, axis=0)


def overall(v: dict) -> float:
    outcomes = sum(v["greedy"].values(), [])
    if len(outcomes) != 500:
        raise ValueError("Missing endpoint outcomes")
    return mean(int(e["end_reason"] == "solved") for e in outcomes)


def summarize(arm: str, seed: int, data: dict) -> dict:
    rows = data["rows"]
    end = rows[-1]
    if len(rows) != CYCLES + 1 or end["environment_steps"] != 20480:
        raise ValueError("Incomplete study")
    v = end["validation"]
    drift = end["drift"]
    return dict(
        arm=arm,
        seed=seed,
        resumed=bool(data["resumed"]),
        greedy=v["greedy6"]["rate"],
        sampled=v["sampled6"]["rate"],
        reward=v["sampled6"]["reward"],
        overall=overall(v),
        last3=mean(r["validation"]["greedy6"]["rate"] for r in rows[-3:]),
        mse=end["final"]["mse"],
        ev=end["final"]["explained_variance"],
        kl=drift["kl"],
        agreement=drift["agreement"],
        **drift["relative"],
        steps=end["total_optimizer_steps"],
        seconds=sum(
            r["sync_seconds"] + r["rollout_seconds"] + r["update_seconds"] for r in rows[1:]
        ),
        warm_seconds=data["warmup"]["seconds"],
        wall=data["wall_seconds"],
        peak_mib=data["peak_bytes"] / 2**20,
        **{f"size{k}": x for k, x in v["sizes"].items()},
    )


def compare(data: dict) -> dict:
    runs = [summarize(a, s, d) for (a, s), d in data.items()]
    start = data["PPO-A", 42]["rows"][0]["validation"]
    schedule = [e["puzzle_index"] for e in start["greedy"]["6"]]
    for (a, s), d in data.items():
        for i, row in enumerate(d["rows"]):
            if [e["puzzle_index"] for e in row["validation"]["greedy"]["6"]] != schedule:
                raise ValueError("Validation schedule changed")
            if row["cycle"] != i or row["environment_steps"] != i * 2048:
                raise ValueError("Invalid cycle budget")
            if i and row["behavior_version"] != d["rows"][i - 1]["policy_version"]:
                raise ValueError("Broken policy chain")
        if d["rows"][0]["validation"] != start:
            raise ValueError("Unmatched baseline")
        for k in ("fit", "diagnostic"):
            if d["preliminary"][k]["digest"] != data["PPO-A", s]["preliminary"][k]["digest"]:
                raise ValueError("Unmatched preliminary data")
        if d["rows"][1]["digest"] != data["PPO-A", s]["rows"][1]["digest"] and a == "PPO-B":
            raise ValueError("Initial joint rollout mismatch")
    intervals = {}
    for mode in ("greedy", "sampled"):
        outcomes = {"V2-D": np.stack([scores(start, mode)] * len(SEEDS))}
        for a in ARMS:
            outcomes[a] = np.stack(
                [scores(data[a, s]["rows"][-1]["validation"], mode) for s in SEEDS]
            )
        intervals[mode] = {
            f"{b} minus {a}": paired(outcomes[b], outcomes[a]) for a, b in combinations(outcomes, 2)
        }
    return dict(
        runs=runs,
        warmup={str(s): data["PPO-C", s]["warmup"] for s in SEEDS},
        totals=dict(
            joint_seconds=sum(r["seconds"] for r in runs),
            warm_seconds=sum(r["warm_seconds"] for r in runs if r["arm"] == "PPO-C"),
            optimizer_steps=sum(r["steps"] for r in runs),
            peak_mib=max(r["peak_mib"] for r in runs),
        ),
        reference=dict(sizes=start["sizes"], overall=overall(start), sampled=start["sampled6"]),
        arms={a: aggregate([r for r in runs if r["arm"] == a]) for a in ARMS},
        intervals=intervals,
    )


def render(result: dict, data: dict) -> str:
    ref = result["reference"]
    arms = result["arms"]
    runs = result["runs"]
    html = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <title>Controlled PPO stabilization · PuzzlePilot</title><style>{STYLE}</style>
    <main><header><small>PUZZLEPILOT AI / PHASE 7E.1</small>
    <h1>Can PPO preserve the supervised policy?</h1>
    <p>V2-D solved 86% greedily and {ref["sampled"]["rate"]:.2%} stochastically on 6×6.
    Its greedy rate across all sizes was {ref["overall"]:.2%}.</p>
    A uses joint Adam at 3e-5. B reduces backbone and actor rates to 1e-5.
    C adds four critic-only passes before A. Each run uses 20,480 fresh transitions.
    Resumed runs reset live boards and may diverge from uninterrupted runs.</header>
    <section><h2>Final validation across seeds</h2>
    Rates are fractions. The engineering screen flags greedy means below 0.84.
    SD measures training-seed variability. Stochastic results average seeds 701–703.</section>"""
    ]
    html.append(
        table(
            "Three training seeds per arm",
            "Arm|Greedy|SD|Worst|Cycles 8–10|Sampled|SD|Return|All 500|Flag",
            [
                [
                    a,
                    d["mean"]["greedy"],
                    d["sd"]["greedy"],
                    d["worst"],
                    d["mean"]["last3"],
                    d["mean"]["sampled"],
                    d["sd"]["sampled"],
                    d["mean"]["reward"],
                    d["mean"]["overall"],
                    d["regressive"],
                ]
                for a, d in arms.items()
            ],
        )
    )
    screened = [a for a, stats in arms.items() if stats["regressive"]]
    totals = result["totals"]
    html.append(f"""<section><h2>Screening result</h2>
    <p>Potentially regressive conditions include {", ".join(screened) or "none"}.
    The comparison uses the final cycle for every run.</p>
    <p>{totals["optimizer_steps"]:,} joint steps took {totals["joint_seconds"]:.1f} s
    including rollout collection and update diagnostics. Warm-up took another
    {totals["warm_seconds"]:.2f} s. Peak PyTorch allocation was
    {totals["peak_mib"]:.1f} MiB.</p></section>""")
    html.append('<div class="grid">')
    for title, path in {
        "Greedy solve rate": "validation.greedy6.rate",
        "Stochastic solve rate": "validation.sampled6.rate",
        "Stochastic mean return": "validation.sampled6.reward",
        "Critic MSE": "final.mse",
        "Explained variance": "final.explained_variance",
        "Exact KL from behavior": "final.exact_kl",
        "Approximate KL": "final.approx_kl",
        "Clip fraction": "final.clip_fraction",
        "Entropy (nats)": "final.entropy",
        "KL from V2-D (nats)": "drift.kl",
        "Greedy agreement with V2-D": "drift.agreement",
        "Mean gradient norm before clipping": "means.gradient_norm",
    }.items():
        x = list(range(int(path.startswith(("means", "final"))), CYCLES + 1))

        def point(arm, seed, i, path=path):
            r = data[arm, seed]["rows"][i]
            for key in path.split("."):
                r = r[key]
            return r

        html.append(
            chart(
                title,
                x,
                {a: [mean(point(a, s, i) for s in SEEDS) for i in x] for a in ARMS},
                "PPO cycle · seed mean",
            )
        )
    html.append("""</div><section>Cycle zero follows any warm-up. Critic and behavior
    curves rescore each training rollout after its update. V2-D drift uses fixed
    validation observations along original greedy trajectories. Relative parameter
    changes divide L2 displacement by initial L2 norm.</section>""")

    for title, fields in {
        "Seed outcomes": "greedy sampled reward overall last3 mse ev",
        "Greedy by size": "size4 size5 size6 size7 size8",
        "Actor drift": "kl agreement backbone actor_head critic_head",
        "PPO runtime and peak allocation": "steps seconds warm_seconds wall peak_mib resumed",
    }.items():
        keys = ["arm", "seed", *fields.split()]
        rows = [[r[k] for k in keys] for r in runs]
        if "size4" in keys or "kl" in keys:
            rows.extend(
                [arm, "Mean", *(stats["mean"][k] for k in keys[2:])] for arm, stats in arms.items()
            )
        if "size4" in keys:
            rows.insert(0, ["V2-D", "—", *ref["sizes"].values()])
        html.append(table(title, "|".join(keys), rows))
    warm = []
    for s in SEEDS:
        w = data["PPO-C", s]["warmup"]
        warm.append(
            [
                s,
                w["steps"],
                w["seconds"],
                w["before"]["fit"],
                w["after"]["fit"],
                w["before"]["independent"],
                w["after"]["independent"],
                w["actor_exact"],
            ]
        )
    html.append(
        table(
            "Critic-only fitting · fixed targets",
            "Seed|Steps|Seconds|Fit before|After|Independent before|After|Actor exact",
            warm,
        )
    )
    for mode, pairs in result["intervals"].items():
        html.append(
            table(
                f"Paired {mode} differences · 95% percentile intervals",
                "Comparison|Difference|Low|High",
                [[k, *p.values()] for k, p in pairs.items()],
            )
        )
    html.append("""<section>10,000 resamples of 100 validation puzzles keep every seed
    together. Intervals describe puzzle uncertainty conditional on these seeds.
    The screening threshold is independent of statistical significance.
    Wall seconds include evaluation and exclude shared preliminary collection.</section>
    </main></html>""")
    return "".join(html)


def report(root: Path) -> dict:
    if read_json(root / "protocol.json") != protocol():
        raise ValueError("Protocol mismatch")
    data = {}
    for arm in ARMS:
        for seed in SEEDS:
            path = root / arm / str(seed)
            if not (path / "final.pt").exists():
                raise ValueError(f"Incomplete run {path}")
            data[arm, seed] = read_json(path / "history.json")
    result = compare(data)
    write_json(root / "comparison.json", result)
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["runs"][0]))
        writer.writeheader()
        writer.writerows(result["runs"])
    atomic_text(root / "ppo_stabilization.html", render(result, data))
    return result

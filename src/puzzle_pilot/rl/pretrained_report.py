"""Pair puzzle outcomes across seeds and select a final development candidate."""

import csv
from collections import Counter
from io import StringIO
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.training.run_files import atomic_text, write_json

from .pretrained_study import ARMS, DATASET, EVALUATIONS, SEEDS, initialize, protocol
from .pretrained_validation import batches, integrity, legacy_sources, score
from .puzzle_source import SIZES, PuzzleSource
from .scratch_report import moments, outcomes, paired
from .scratch_study import evaluate_size

ROOT = Path("experiments/phase7f")
SCRATCH = ROOT.parent / "phase7e3"
BASE = "V2-D"
S1 = "RL-S1"
P1, P2 = ARMS


def select(finals: dict) -> str:
    """Rank final seed totals only. All validation denominators are matched."""

    def key(arm):
        runs = finals[arm]
        if set(runs) != set(SEEDS):
            raise ValueError("Require three final seeds")
        return (
            sum(v["greedy"]["summary"]["solved"] for v in runs.values()),
            sum(v["stochastic"]["summary"]["solved"] for v in runs.values()),
            -mean(v["actions"]["reference_to_current"] for v in runs.values()),
        )

    return max(ARMS, key=key)


def paired_scores(left: dict, right: dict, mode: str) -> dict:
    deltas = {}
    for n in SIZES:
        rows = []
        indices = None
        for seed in SEEDS:
            ids, a = outcomes(left[seed], mode, n)
            other, b = outcomes(right[seed], mode, n)
            if ids != other or (indices is not None and indices != ids):
                raise ValueError("Unmatched validation puzzles")
            indices = ids
            rows.append(a - b)
        deltas[str(n)] = np.stack(rows)
    result = paired(deltas)
    result["large"] = paired({n: deltas[n] for n in ("7", "8")})["overall"]
    combined = np.concatenate(list(deltas.values()), axis=1)

    def counts(x):
        return dict(wins=int((x > 0).sum()), losses=int((x < 0).sum()), ties=int((x == 0).sum()))

    result["pairs"] = counts(combined)
    result["by_seed"] = [counts(x) for x in combined]
    result["by_puzzle"] = counts(combined.mean(axis=0))
    return result


def budget(history: list) -> dict:
    steps = [r["optimizer_steps"] for r in history]
    return dict(
        cycles=len(history),
        stops=sum(r["kl_stop"] for r in history),
        updates=sum(steps),
        histogram=dict(sorted(Counter(steps).items())),
        collection=sum(r["rollout_seconds"] for r in history),
        optimization=sum(r["optimization_seconds"] for r in history),
        max_initial_log_error=max(r["initial"]["max_log_prob_change"] for r in history),
        exact_above=sum(r["final"]["exact_kl"] > 0.02 for r in history),
    )


def summarize(data: dict) -> dict:
    result = {}
    for mode in ("greedy", "stochastic"):
        by_seed = {}
        for seed, evaluation in data.items():
            item = evaluation[mode]
            by_seed[seed] = dict(
                overall=item["summary"]["solve_rate"],
                macro=item["summary"]["macro_rate"],
                large=mean(
                    np.concatenate([outcomes(evaluation, mode, n)[1] for n in (7, 8)])
                ).item(),
                **{k: v["solve_rate"] for k, v in item["sizes"].items()},
            )
        result[mode] = {k: moments([r[k] for r in by_seed.values()]) for k in by_seed[42]}
        result[mode]["per_seed"] = by_seed
    return result


def csv_rows(runs: dict) -> str:
    out = StringIO()
    writer = csv.writer(out)
    writer.writerow(
        [
            "run",
            "cycle",
            "solved",
            "greedy",
            "macro",
            "stochastic",
            "placements",
            "dead_end",
            "invalid",
            "top1",
            "top3",
            "mass",
            "agreement",
            "kl",
            "legacy",
            "critic_mse",
            "updates",
            "stops",
            "seconds",
            "peak_mib",
        ]
    )
    for name, run in runs.items():
        for cycle, v in run["scores"].items():
            g = v["greedy"]["summary"]
            a = v["actions"]["groups"]["all"]
            end = (
                [] if cycle != "60" else [run["updates"], run["stops"], run["seconds"], run["peak"]]
            )
            writer.writerow(
                [
                    name,
                    cycle,
                    g["solved"],
                    g["solve_rate"],
                    g["macro_rate"],
                    v.get("stochastic", {}).get("summary", {}).get("solve_rate"),
                    g["mean_length"],
                    g["dead_end_rate"],
                    g["invalid_action_rate"],
                    a["top1_accuracy"],
                    a["top3_accuracy"],
                    a["correct_mass"],
                    v["actions"]["agreement"],
                    v["actions"]["reference_to_current"],
                    v.get("legacy", {}).get("summary", {}).get("solved"),
                    v.get("critic", {}).get("overall", {}).get("mse"),
                    *(end or [None] * 4),
                ]
            )
    return out.getvalue()


@torch.no_grad()
def verify_final(path: Path, sources: dict) -> None:
    """Tie recorded greedy decisions to the exact final checkpoint on disk."""
    file = path / "final.pt"
    if not file.samefile(path / "cycle-60.pt"):
        raise ValueError("Final checkpoint link changed")
    receipt = path / "verified.json"
    identity = {
        p.name: sha256_file(p)
        for p in (file, path / "validation-60.json", path / "validation_history.json")
    }
    if receipt.exists():
        if read_json(receipt) != identity:
            raise ValueError("Verified final checkpoint or scores changed")
        return
    model = initialize(42).eval()
    state = torch.load(file, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if model_fingerprint(model) != read_json(path / "history.json")[-1]["policy_version"]:
        raise ValueError("Final policy mismatch")
    results = read_json(path / "validation-60.json")["greedy"]["samples"]
    for n, source in sources.items():
        trial = evaluate_size(model, source, None, replay=True)
        if trial != results[str(n)]["None"]:
            raise ValueError("Final greedy replay mismatch")
    write_json(receipt, identity)


@torch.no_grad()
def diagnose() -> None:
    torch.set_num_threads(4)
    write_json(ROOT / "development_checksums.json", integrity())
    sources = {n: PuzzleSource.from_dataset(n, "validation") for n in SIZES}
    legacy = legacy_sources()
    cache = list(batches(sources))
    for arm in ARMS:
        for seed in SEEDS:
            path = ROOT / arm / str(seed)
            if (path / "summary.json").exists():
                if not (path / "validation_history.json").exists() or "60" not in read_json(
                    path / "validation_history.json"
                ):
                    score(path, cache, sources, legacy)
                    print(f"Scored {arm}/{seed}", flush=True)
                verify_final(path, sources)


def compare() -> dict:
    if protocol(DATASET) != read_json(ROOT / "protocol.json"):
        raise ValueError("Frozen protocol mismatch")
    runs = {}
    histories = {}
    finals = {a: {} for a in ARMS}
    data = {a: {} for a in (*ARMS, BASE, S1)}
    for arm in (*ARMS, S1, "RL-S2"):
        histories[arm] = []
        for seed in SEEDS:
            path = (ROOT if arm in ARMS else SCRATCH) / arm / str(seed)
            h = read_json(path / "history.json")
            if (
                len(h) != 60
                or h[-1]["environment_steps"] != 122880
                or sum(x["optimizer_steps"] for x in h) != h[-1]["total_optimizer_steps"]
            ):
                raise ValueError("Incomplete budget")
            histories[arm].extend(h)
            if arm in data:
                data[arm][seed] = read_json(path / "validation-60.json")
            if arm == P1:
                data[BASE][seed] = read_json(path / "validation-00.json")
            if arm in ARMS:
                summary = read_json(path / "summary.json")
                scores = read_json(path / "validation_history.json")
                if (
                    list(map(int, scores)) != list(EVALUATIONS)
                    or scores["60"]["greedy"]["summary"]["solved"]
                    != summary["validation"]["60"]["solved"]
                ):
                    raise ValueError("Incomplete validation")
                finals[arm][seed] = scores["60"]
                runs[f"{arm}/{seed}"] = budget(h) | dict(
                    scores=scores,
                    seconds=summary["elapsed_seconds"],
                    peak=summary["gpu_peak_allocated_mib"],
                    reserved=summary["gpu_peak_reserved_mib"],
                    best=summary["best_validation_cycle"],
                )
    chosen = select(finals)
    path = ROOT / chosen / "42" / "final.pt"
    manifest = dict(
        condition=chosen,
        seed=42,
        cycle=60,
        path=path.as_posix(),
        sha256=sha256_file(path),
        supervised=BASE,
        rule=read_json(ROOT / "protocol.json")["selection"],
    )
    comparisons = {
        f"{a} - {b}": {
            mode: paired_scores(data[a], data[b], mode) for mode in ("greedy", "stochastic")
        }
        for a, b in ((P2, BASE), (P1, BASE), (P2, P1), (P1, S1), (P2, S1))
    }
    return dict(
        runs=runs,
        candidate=manifest,
        comparisons=comparisons,
        performance={a: summarize(d) for a, d in data.items()},
        budgets={a: budget(h) for a, h in histories.items()},
    )


def report() -> None:
    from .pretrained_dashboard import render

    result = compare()
    write_json(ROOT / "summary.json", result)
    write_json(ROOT / "candidate.json", result["candidate"])
    atomic_text(ROOT / "summary.csv", csv_rows(result["runs"]))
    atomic_text(ROOT / "pretrained_ppo_comparison.html", render(result))

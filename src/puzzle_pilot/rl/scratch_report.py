"""Score frozen scratch PPO results and render a standalone comparison."""

from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import GameStatus
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import ActorCriticConfig, PuzzleActorCritic
from puzzle_pilot.training.run_files import atomic_text, write_json

from .ppo_report import STYLE, chart, table
from .puzzle_source import SIZES, PuzzleSource
from .scratch_study import (
    ARMS,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    EVALUATIONS,
    SEEDS,
    evaluate_size,
    schedule,
    stream,
)


def moments(values: list[float]) -> dict:
    """Describe variation across the independently trained seeds."""
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None}


def paired(deltas: dict[str, np.ndarray]) -> dict:
    """Resample puzzles by size, with all paired seed outcomes kept on each puzzle."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    conditional = {}
    for n, delta in deltas.items():
        if delta.ndim != 2 or not all(delta.shape):
            raise ValueError("Expected seed-by-puzzle deltas within each board size")
        per_puzzle = delta.mean(axis=0)
        draws = rng.integers(len(per_puzzle), size=(BOOTSTRAP_DRAWS, len(per_puzzle)))
        conditional[n] = (per_puzzle[draws].mean(axis=1), delta.mean(axis=1), len(per_puzzle))

    def interval(draws, by_seed):
        low, high = np.percentile(draws, (2.5, 97.5))
        return {
            **moments(by_seed.tolist()),
            "low": float(low),
            "high": float(high),
            "seed_deltas": by_seed.tolist(),
        }

    def combine(weighted: bool):
        weights = [count if weighted else 1 for _, _, count in conditional.values()]
        return interval(
            np.average([draw for draw, _, _ in conditional.values()], axis=0, weights=weights),
            np.average([seed for _, seed, _ in conditional.values()], axis=0, weights=weights),
        )

    return {
        "overall": combine(True),
        "macro": combine(False),
        "sizes": {n: interval(draw, seeds) for n, (draw, seeds, _) in conditional.items()},
    }


def outcomes(evaluation: dict, mode: str, size: int) -> tuple[list[int], np.ndarray]:
    """Match puzzle indices and average fixed evaluation repeats within each puzzle."""
    trials = evaluation[mode]["samples"][str(size)].values()
    ids = None
    solved = []
    for run in trials:
        by_id = {row["puzzle_index"]: row["end_reason"] == "solved" for row in run["outcomes"]}
        if len(by_id) != len(run["outcomes"]) or (ids is not None and ids != sorted(by_id)):
            raise ValueError("Validation trials have inconsistent puzzle IDs")
        ids = sorted(by_id)
        solved.append([by_id[i] for i in ids])
    return ids, np.mean(solved, axis=0)


def contrast(evaluations: dict, cycle: int | None, mode: str) -> dict:
    """Pair at one budget or integrate each matched puzzle's learning curve."""
    budgets = EVALUATIONS if cycle is None else (cycle,)
    deltas = {}
    for n in SIZES:
        rows = []
        expected_ids = None
        for seed in SEEDS:
            differences = []
            for budget in budgets:
                left, right = (outcomes(evaluations[a, seed][budget], mode, n) for a in ARMS)
                if left[0] != right[0] or (expected_ids is not None and left[0] != expected_ids):
                    raise ValueError("Matched comparison requires the same validation puzzles")
                expected_ids = left[0]
                differences.append(right[1] - left[1])
            rows.append(
                np.trapezoid(differences, budgets, axis=0) / budgets[-1]
                if cycle is None
                else differences[0]
            )
        deltas[str(n)] = np.stack(rows)
    return paired(deltas)


def retention(rates: dict[int, float], size: int) -> dict:
    """Compare validation at direct exposure boundaries and the final budget."""
    stage = (size - SIZES[0] + 1) * 12
    before = rates[stage - 12]
    return {
        "initial": rates[0],
        "before_direct_exposure": before,
        "pre_exposure_change": before - rates[0],
        "stage_end": rates[stage],
        "final": rates[EVALUATIONS[-1]],
        "best_observed": max(rates.values()),
        "final_minus_stage": rates[EVALUATIONS[-1]] - rates[stage],
    }


def sparsity(history: list[dict], n: int) -> dict:
    rows = [r for r in history if r["board_size"] == n]
    episodes = sum(r["episodes"] for r in rows)
    wins = sum(r["positive"] for r in rows)
    losses = sum(r["negative"] for r in rows)
    transition_count = sum(
        r["environment_steps"] - (history[i - 1]["environment_steps"] if i else 0)
        for i, r in enumerate(history)
        if r["board_size"] == n
    )
    average_return = (wins - losses) / episodes if episodes else None
    first = next((r["first_success"] for r in rows if r["first_success"]), None)
    if first is not None:
        size_cycle = next(i for i, row in enumerate(rows) if row["cycle"] == first["cycle"])
        first = first | {
            "size_transition": size_cycle * 2048 + (first["global_transition"] - 1) % 2048 + 1
        }
    return {
        "successes": wins,
        "episodes": episodes,
        "positive_reward_frequency": wins / transition_count,
        "successful_trajectory_frequency": wins / episodes if episodes else None,
        "zero_success_rollout_fraction": mean(r["zero_success"] for r in rows),
        "return_variance": 1 - average_return**2 if average_return is not None else None,
        "entropy": mean(r["behavior_entropy"] for r in rows),
        "first_entropy": rows[0]["behavior_entropy"],
        "last_entropy": rows[-1]["behavior_entropy"],
        "first_success": first,
    }


def read_run(root: Path, arm: str, seed: int) -> tuple[dict, list[dict], dict]:
    path = root / arm / str(seed)
    summary = read_json(path / "summary.json")
    history = read_json(path / "history.json")
    evaluations = {cycle: read_json(path / f"validation-{cycle:02}.json") for cycle in EVALUATIONS}
    expected_sizes = schedule(arm, seed)
    if (
        [r["board_size"] for r in history] != expected_sizes
        or [r["environment_steps"] for r in history] != list(range(2048, 122881, 2048))
        or summary["total_transitions"] != 122880
        or summary["per_size_transitions"] != dict.fromkeys(map(str, SIZES), 24576)
        or not (path / "final.pt").samefile(path / "cycle-60.pt")
        or any(e["greedy"]["summary"]["puzzles"] != 500 for e in evaluations.values())
    ):
        raise ValueError(f"Incomplete or unmatched training budget for {arm}/{seed}")
    return summary, history, evaluations


def references(root: Path) -> dict:
    heuristics = read_json(root.parent / "phase6b" / "comparison.json")
    random = heuristics["heuristic_rollouts"]["random"]
    frozen = read_json(root.parent / "phase7b" / "validation.json")
    return {
        "random": {
            "overall": random["overall"]["solve_rate"],
            "sizes": {n: row["solve_rate"] for n, row in random["by_size"].items()},
            "trials": random["overall"]["episodes"],
        },
        "contextual_supervised": {
            "overall": frozen["solved"] / frozen["puzzles"],
            "sizes": {n: row["solved"] / row["puzzles"] for n, row in frozen["by_size"].items()},
        },
    }


def verify_final(root: Path, arm: str, seed: int, history: list[dict], evaluation: dict) -> None:
    """Match the saved final tensors to a greedy replay over every validation board."""
    directory = root / arm / str(seed)
    checkpoint = directory / "final.pt"
    expected = {
        "checkpoint_sha256": sha256_file(checkpoint),
        "policy_version": history[-1]["policy_version"],
        "greedy": evaluation["greedy"]["samples"],
    }
    receipt = directory / "final_validation_receipt.json"
    if receipt.exists() and read_json(receipt) == expected:
        return
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (
        saved["rollouts"] != EVALUATIONS[-1]
        or saved["environment_steps"] != 122880
        or saved["initialization"] != "random"
        or saved["actor_source"] is not None
        or saved["reference_actor"] is not None
    ):
        raise ValueError("Final checkpoint has incorrect budget or initialization provenance")
    model = PuzzleActorCritic(ActorCriticConfig.from_dict(saved["model_config"]))
    model.load_state_dict(saved["model"], strict=True)
    if (
        model_fingerprint(model) != saved["policy_version"]
        or saved["policy_version"] != expected["policy_version"]
    ):
        raise ValueError("Final checkpoint tensors disagree with final history")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        for n in SIZES:
            replay = evaluate_size(model, PuzzleSource.from_dataset(n, "validation"), None)
            if replay != expected["greedy"][str(n)]["None"]:
                raise ValueError(f"Final checkpoint {arm}/{seed} failed greedy replay at size {n}")
    finally:
        torch.set_num_threads(threads)
    write_json(receipt, expected)


def first_puzzle(record: dict, n: int, summary: dict) -> int:
    """Replay the privately drawn training layout and verify its recorded solution path."""
    source = PuzzleSource.from_dataset(n, "train")
    episode_number, slot = divmod(record["episode_id"], 32)
    start = max(
        [0] + [r["cycle"] for r in summary["recovery_events"] if r["cycle"] < record["cycle"]]
    )
    rng = np.random.default_rng(stream(summary["seed"], "puzzles", n, start, slot))
    index = source.puzzle_indices[
        int(rng.integers(len(source.puzzle_indices), size=episode_number + 1)[-1])
    ]
    board = source.empty_board(index)
    for action in record["actions_row_major"]:
        board.place_queen(*divmod(action, n))
    if board.status is not GameStatus.SOLVED:
        raise ValueError("First successful episode did not replay on its drawn puzzle")
    return index


def per_run(summary: dict, history: list[dict], evaluations: dict) -> dict:
    curve = {cycle: e["greedy"]["summary"]["solve_rate"] for cycle, e in evaluations.items()}
    sparse = {str(n): sparsity(history, n) for n in SIZES}
    for n, scores in sparse.items():
        if first := scores["first_success"]:
            first["puzzle_index"] = first_puzzle(first, int(n), summary)
    return {
        "summary": summary,
        "curve": curve,
        "validation_by_size": {
            cycle: {n: row["solve_rate"] for n, row in e["greedy"]["sizes"].items()}
            for cycle, e in evaluations.items()
        },
        "sample_efficiency": float(
            np.trapezoid(list(curve.values()), EVALUATIONS) / EVALUATIONS[-1]
        ),
        "retention": {
            str(n): retention(
                {
                    cycle: e["greedy"]["sizes"][str(n)]["solve_rate"]
                    for cycle, e in evaluations.items()
                },
                n,
            )
            for n in SIZES
        },
        "sparsity": sparse,
        "endpoints": {
            str(cycle): {
                mode: {k: v for k, v in data.items() if k != "samples"}
                for mode, data in evaluations[cycle].items()
            }
            for cycle in (0, 60)
        },
        "kl_stops": sum(r["kl_stop"] for r in history),
        "collection_seconds": sum(r["rollout_seconds"] for r in history),
        "optimization_seconds": sum(r["optimization_seconds"] for r in history),
        "history": history,
    }


def compare(root: Path) -> dict:
    raw = {(arm, seed): read_run(root, arm, seed) for arm in ARMS for seed in SEEDS}
    for (arm, seed), (_, history, evaluations_at_budget) in raw.items():
        verify_final(root, arm, seed, history, evaluations_at_budget[EVALUATIONS[-1]])
    evaluations = {k: v[2] for k, v in raw.items()}
    for seed in SEEDS:
        if raw[ARMS[0], seed][0]["initial_identity"] != raw[ARMS[1], seed][0]["initial_identity"]:
            raise ValueError("Recorded initializations differ within a matched pair")
    runs = {arm: {str(seed): per_run(*raw[arm, seed]) for seed in SEEDS} for arm in ARMS}
    by_arm = {}
    for arm, seeds in runs.items():
        by_arm[arm] = {
            "greedy_curve": {
                cycle: moments([r["curve"][cycle] for r in seeds.values()]) for cycle in EVALUATIONS
            },
            "sample_efficiency": moments([r["sample_efficiency"] for r in seeds.values()]),
            "final": {
                mode: {
                    "overall": moments(
                        [
                            r["endpoints"]["60"][mode]["summary"]["solve_rate"]
                            for r in seeds.values()
                        ]
                    ),
                    "macro": moments(
                        [
                            r["endpoints"]["60"][mode]["summary"]["macro_rate"]
                            for r in seeds.values()
                        ]
                    ),
                    "sizes": {
                        str(n): moments(
                            [
                                r["endpoints"]["60"][mode]["sizes"][str(n)]["solve_rate"]
                                for r in seeds.values()
                            ]
                        )
                        for n in SIZES
                    },
                }
                for mode in ("greedy", "stochastic")
            },
        }
    all_runs = [r for seeds in runs.values() for r in seeds.values()]
    return {
        "runs": runs,
        "by_arm": by_arm,
        "paired_greedy": {c: contrast(evaluations, c, "greedy") for c in EVALUATIONS},
        "paired_stochastic": contrast(evaluations, 60, "stochastic"),
        "paired_sample_efficiency": contrast(evaluations, None, "greedy"),
        "references": references(root),
        "recorded_execution_seconds": read_json(root / "execution.json")["invocation_seconds"],
        "total_run_seconds": sum(r["summary"]["elapsed_seconds"] for r in all_runs),
        "total_collection_seconds": sum(r["collection_seconds"] for r in all_runs),
        "total_optimization_seconds": sum(r["optimization_seconds"] for r in all_runs),
        "peak_gpu_allocated_mib": max(r["summary"]["gpu_peak_allocated_mib"] for r in all_runs),
        "peak_gpu_reserved_mib": max(r["summary"]["gpu_peak_reserved_mib"] for r in all_runs),
    }


def render(result: dict) -> str:
    comparisons = result["paired_greedy"]
    final_ci = comparisons[60]["overall"]
    main_curve = chart(
        "Overall greedy validation",
        list(EVALUATIONS),
        {
            arm: [v["mean"] for v in data["greedy_curve"].values()]
            for arm, data in result["by_arm"].items()
        },
        "Completed PPO cycles",
    )
    stats = table(
        "Paired greedy effect at matching budgets (percentage points)",
        "Cycles|Transitions|Curriculum minus mixed|Puzzle CI low|Puzzle CI high|Seed SD",
        [
            (c, c * 2048, *[100 * x["overall"][k] for k in ("mean", "low", "high", "sd")])
            for c, x in comparisons.items()
        ],
    )
    sizes = table(
        "Final greedy validation by board size (percent)",
        "Board size|Mixed|Curriculum|Uniform legal sampled reference|Frozen V2-D context|"
        "Paired low (pp)|Paired high (pp)",
        [
            (
                n,
                *[
                    100 * result["by_arm"][a]["final"]["greedy"]["sizes"][str(n)]["mean"]
                    for a in ARMS
                ],
                *[100 * ref["sizes"][str(n)] for ref in result["references"].values()],
                *[100 * comparisons[60]["sizes"][str(n)][k] for k in ("low", "high")],
            )
            for n in SIZES
        ],
    )
    secondary = table(
        "Final secondary comparisons (percentage points)",
        "Metric|Curriculum minus mixed|Puzzle CI low|Puzzle CI high|Seed SD",
        [
            (label, *[100 * contrast_row[k] for k in ("mean", "low", "high", "sd")])
            for label, contrast_row in (
                ("Greedy macro", comparisons[60]["macro"]),
                ("Stochastic overall", result["paired_stochastic"]["overall"]),
                ("Stochastic macro", result["paired_stochastic"]["macro"]),
                ("Greedy curve average", result["paired_sample_efficiency"]["overall"]),
            )
        ],
    )
    body = [main_curve, stats, sizes, secondary]
    body.append(
        "<div class='grid'>"
        + "".join(
            chart(
                f"{n}×{n} validation",
                list(EVALUATIONS),
                {
                    arm: [
                        mean(run["validation_by_size"][cycle][str(n)] for run in seeds.values())
                        for cycle in EVALUATIONS
                    ]
                    for arm, seeds in result["runs"].items()
                },
                "Completed PPO cycles",
            )
            for n in SIZES
        )
        + "</div>"
    )
    for arm, seeds in result["runs"].items():
        for seed, run in seeds.items():
            path = run["summary"]
            body.append(
                f'<details data-arm="{arm}" data-seed="{seed}"><summary>{arm} / {seed}</summary>'
            )
            body.append(
                table(
                    "Validation and runtime",
                    "Initial greedy|Final greedy|Initial sampled|Final sampled|Curve average|"
                    "Adam steps|KL stops|Seconds|Peak allocated MiB|Peak reserved MiB",
                    [
                        (
                            run["curve"][0],
                            run["curve"][60],
                            run["endpoints"]["0"]["stochastic"]["summary"]["solve_rate"],
                            run["endpoints"]["60"]["stochastic"]["summary"]["solve_rate"],
                            run["sample_efficiency"],
                            path["total_optimizer_steps"],
                            run["kl_stops"],
                            path["elapsed_seconds"],
                            path["gpu_peak_allocated_mib"],
                            path["gpu_peak_reserved_mib"],
                        )
                    ],
                )
            )
            body.append(
                table(
                    "Curriculum boundaries and corresponding mixed budgets",
                    "Size|Initial|Before direct curriculum stage|Change before stage|Stage end|"
                    "Final|"
                    "Best observed|Final minus stage",
                    [(n, *data.values()) for n, data in run["retention"].items()],
                )
            )
            body.append(
                table(
                    "Sparse rewards and first solved trajectories",
                    "Size|Solved|Episodes|Positive reward / step|Solved / episode|"
                    "Zero-success cycles|Return variance|Mean entropy|First entropy|Last entropy|"
                    "First cycle|Global transition|Size transition|Global episode|Size episode|"
                    "Training puzzle|Actions (row-major)",
                    [
                        (
                            n,
                            *[value for key, value in scores.items() if key != "first_success"],
                            *[
                                first.get(k)
                                for k in (
                                    "cycle",
                                    "global_transition",
                                    "size_transition",
                                    "global_episode",
                                    "size_episode",
                                    "puzzle_index",
                                    "actions_row_major",
                                )
                            ],
                        )
                        for n, scores in run["sparsity"].items()
                        for first in [scores["first_success"] or {}]
                    ],
                )
            )
            body.append(
                table(
                    "Independent stochastic critic evaluation",
                    "Cycle|Size|States|MSE|Constant-mean MSE|Explained variance|Mean V|Mean return",
                    [
                        (cycle, n, *scores.values())
                        for cycle, value in run["endpoints"].items()
                        for n, scores in value["stochastic"]["critic"].items()
                    ],
                )
            )
            body.append(
                table(
                    "Validation endpoints",
                    "Cycle|Mode|Group|Episodes|Solve rate|Mean return|Moves|Invalid action rate",
                    [
                        (
                            cycle,
                            mode,
                            group,
                            row["puzzles"],
                            row["solve_rate"],
                            row["mean_return"],
                            row["mean_length"],
                            row["invalid_action_rate"],
                        )
                        for cycle, modes in run["endpoints"].items()
                        for mode, entry in modes.items()
                        for group, row in {
                            "all": entry["summary"],
                            **entry["sizes"],
                            "zero singleton": entry["zero_singleton"],
                            "high search cost": entry["high_search_cost"],
                        }.items()
                    ],
                )
            )
            body.append(
                "<div class='grid'>"
                + "".join(
                    chart(
                        title,
                        [r["cycle"] for r in run["history"]],
                        {arm: [r[key] for r in run["history"]]},
                        "Cycle",
                        ticks=[1, *EVALUATIONS[1:]],
                    )
                    for title, key in [
                        ("Behavior entropy", "behavior_entropy"),
                        ("Training successful episodes", "positive"),
                    ]
                )
                + "</div></details>"
            )
    controls = """
    <section><h2>Run details</h2><label>Condition
    <select id="arm"><option value="">All</option><option>RL-S1</option><option>RL-S2</option>
    </select></label> <label>Training seed <select id="seed"><option value="">All</option>
    <option>42</option><option>43</option><option>44</option></select></label>
    <button id="expand" type="button">Expand visible runs</button></section>
    <script>
    const ids=['arm','seed'], runs=()=>[...document.querySelectorAll('details[data-arm]')];
    for(const id of ids)document.getElementById(id).onchange=()=>runs().forEach(d=>{
      d.hidden=ids.some(k=>document.getElementById(k).value &&
        d.dataset[k]!==document.getElementById(k).value);
    });
    document.getElementById('expand').onclick=()=>runs().filter(d=>!d.hidden)
      .forEach(d=>d.open=true);
    </script>
    """
    insert = next(i for i, item in enumerate(body) if item.startswith("<details"))
    body.insert(insert, controls)
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width, initial-scale=1"><title>Scratch PPO comparison</title>'
        f"<style>{STYLE}details{{background:white;margin:0 0 14px;padding:18px}}"
        "details[hidden]{display:none}</style><main><header>"
        "<h1>Scratch PPO comparison</h1><p>Mixed-size training and a fixed curriculum</p>"
        f"<p>Final paired effect <b>{100 * final_ci['mean']:+.2f} pp</b> "
        f"(95% puzzle interval {100 * final_ci['low']:+.2f} to "
        f"{100 * final_ci['high']:+.2f} pp).</p>"
        f"<p>{result['recorded_execution_seconds']:.1f} execution seconds, including "
        f"{result['total_run_seconds']:.1f} summed run seconds. Peak allocated "
        f"{result['peak_gpu_allocated_mib']:.1f} MiB.</p></header>"
        "<section>Each run uses 122,880 v1.0 training transitions. Each greedy evaluation covers "
        "500 development puzzles. Intervals use 10,000 board-size-stratified puzzle resamples "
        "conditional on the three matched training seeds. The supervised reference provides "
        "context for a different training method and data budget.</section>"
        + "".join(body)
        + "</main></html>"
    )


def report(root: Path) -> dict:
    result = compare(root)
    write_json(root / "comparison.json", result)
    output = root / "scratch_ppo_comparison.html"
    atomic_text(output, render(result))
    print(f"Wrote {output.name}", flush=True)
    return result

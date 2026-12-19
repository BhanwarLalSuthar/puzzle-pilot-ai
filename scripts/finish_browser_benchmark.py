"""Audit browser decisions and regenerate the Phase 8C report without playing again."""

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.run_browser_agent import timing  # noqa: E402

from puzzle_pilot.api.game import EXCLUDED  # noqa: E402
from puzzle_pilot.automation.neural import MODES  # noqa: E402
from puzzle_pilot.automation.result import Outcome  # noqa: E402
from puzzle_pilot.automation.schedule import schedule  # noqa: E402
from puzzle_pilot.data.integrity import sha256_file  # noqa: E402
from puzzle_pilot.data.storage import read_json  # noqa: E402
from puzzle_pilot.environment import PuzzleBoard, decode_action  # noqa: E402
from puzzle_pilot.evaluation.uncertainty import PuzzleBootstrap  # noqa: E402
from puzzle_pilot.generation.canonical import puzzle_fingerprint  # noqa: E402
from puzzle_pilot.training.run_files import write_json  # noqa: E402

OUT = ROOT / "experiments/phase8c"
COUNTERS = (
    "attempted_clicks",
    "confirmed_placements",
    "invalid_actions",
    "unexpected_removals",
    "state_mismatches",
    "timeouts",
    "recovered_timeouts",
    "neural_calls",
)
STAGES = (
    "context_ms",
    "generation_ms",
    "reconstruction_ms",
    "extraction_ms",
    "encoding_ms",
    "inference_ms",
    "solving_ms",
    "execution_ms",
    "total_ms",
    "wall_ms",
)


def category(row: dict) -> str:
    outcome = Outcome(row["outcome"])
    if outcome in {Outcome.SOLVED, Outcome.ALREADY_SOLVED}:
        return "completed"
    if outcome == Outcome.DEAD_END and row["confirmed_placements"] and not row["planning"]:
        return "neural_dead_ends"
    if outcome == Outcome.SEARCH_LIMIT and row["planning"].get("status") == "BUDGET_EXHAUSTED":
        return "budget_exhaustion"
    if outcome in {
        Outcome.SEARCH_LIMIT,
        Outcome.UNSOLVABLE,
        Outcome.INVALID_PLAN,
        Outcome.DEAD_END,
    }:
        return "other_planning_or_initial_state"
    return "automation_failures"


def latencies(rows: list[dict]) -> dict:
    stages = {k: timing([r[k] for r in rows if r[k] is not None]) for k in STAGES}
    for key in ("click_ms", "verification_ms"):
        stages[key] = timing([v for r in rows for v in r[key]])
    for key in ("encoding_ms", "inference_ms", "selection_ms"):
        stages["per_neural_placement_" + key] = timing(
            [d[key] for r in rows for d in r["decisions"] if d["model"]]
        )
    return stages


def summarize(rows: list[dict]) -> dict:
    solved = [r for r in rows if r["completed"]]
    counts = Counter(map(category, rows))
    return dict(
        attempted=len(rows),
        completed=len(solved),
        solve_percent=100 * len(solved) / len(rows),
        neural_dead_ends=counts["neural_dead_ends"],
        budget_exhaustion=counts["budget_exhaustion"],
        automation_failures=counts["automation_failures"],
        other_failures=counts["other_planning_or_initial_state"],
        outcomes=dict(Counter(r["outcome"] for r in rows)),
        **{k: sum(r[k] for r in rows) for k in COUNTERS},
        mean_placements=mean(r["confirmed_placements"] for r in rows),
        mean_neural_calls=mean(r["neural_calls"] for r in rows),
        mean_backtracks=mean(r["planning"].get("backtracks", 0) for r in rows),
        peak_process_mib=max(r["peak_process_mib"] for r in rows),
        cuda_allocated_mib=max(
            (r["cuda_allocated_mib"] for r in rows if r["cuda_allocated_mib"] is not None),
            default=None,
        ),
        all_attempts=latencies(rows),
        successful=latencies(solved),
    )


def comparisons(rows: list[dict], design: dict) -> tuple[dict, dict]:
    config = design["bootstrap"]
    layout = {j["episode_id"]: j["fingerprint"] for j in design["jobs"]}
    sizes = {layout[r["episode_id"]]: r["size"] for r in rows}
    bootstrap = PuzzleBootstrap(sizes, seed=config["seed"], resamples=config["resamples"])
    rates = {}
    for mode in MODES:
        groups = defaultdict(list)
        for r in rows:
            if r["mode"] == mode:
                groups[layout[r["episode_id"]]].append(int(r["completed"]))
        rates[mode] = {key: mean(values) for key, values in groups.items()}
    uncertainty = {
        mode: bootstrap.interval({key: (value, 1) for key, value in scores.items()})
        for mode, scores in rates.items()
    }
    pairs = {a + " minus " + b: bootstrap.paired(rates[a], rates[b]) for a, b in config["pairs"]}
    return pairs, dict(config=config, rates=uncertainty, puzzle_means=rates)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def replay(row: dict, puzzle: dict) -> None:
    """Check a terminal run against the original observed prefix at each revision."""
    label = row["episode_id"]
    board = PuzzleBoard(puzzle["regions"])
    by_revision = {o["revision"]: o for o in row["observations"]}
    decisions = row["decisions"]
    rng = np.random.default_rng(row["sampling_seed"]) if row["mode"] == "rl-sampled" else None
    model = {"supervised": "V2-D", "rl": "RL-P2"}.get(row["mode"].split("-")[0])
    require(row["model"] == model, label)
    require(len(decisions) == row["confirmed_placements"] == row["attempted_clicks"], label)
    require(set(by_revision) == set(range(len(decisions) + 1)), label)
    if not row["planning"]:
        require(len(decisions) == row["neural_calls"], label)
    else:
        require(row["neural_calls"] == row["planning"]["evaluations"], label)
    for depth in range(len(decisions) + 1):
        obs = by_revision[depth]
        require(
            obs["puzzle_id"] == row["puzzle_id"]
            and obs["regions"] == puzzle["regions"]
            and obs["queens"] == np.argwhere(board.queens).tolist()
            and obs["status"] == board.status.value
            and obs["count"] == depth,
            label,
        )
        if depth == len(decisions):
            break
        d = decisions[depth]
        action = d["action"]
        legal = np.flatnonzero(board.get_action_mask()).tolist()
        require(
            d["depth"] == depth
            and d["model"] == model
            and d["mode"] == row["mode"]
            and d["click_ms"] == row["click_ms"][depth]
            and d["verification_ms"] == row["verification_ms"][depth]
            and d["legal_actions"] == legal
            and action in legal
            and (d["row"], d["col"]) == decode_action(action, board.size)
            and d["episode_id"] == label
            and d["fingerprint"] == puzzle["fingerprint"],
            label,
        )
        if row["mode"] != "classical":
            ranking = d["ranking"]
            probs = {c["action"]: c["probability"] for c in ranking}
            require(
                sorted(probs) == legal
                and ranking == sorted(ranking, key=lambda c: (-c["logit"], c["action"]))
                and len(ranking) == len(legal)
                and all(0 <= p <= 1 for p in probs.values())
                and math.isclose(sum(probs.values()), 1, abs_tol=1e-5)
                and probs[action] == d["probability"]
                and ranking[:3] == d["top_three"],
                label,
            )
            if row["mode"].endswith("greedy"):
                require(action == ranking[0]["action"], label)
            if rng is not None:
                weights = [c["probability"] for c in ranking]
                require(
                    action == ranking[int(rng.choice(len(weights), p=weights))]["action"], label
                )
        board.place_queen(d["row"], d["col"])
        require(d["status"] == board.status.value, label)
    require(
        board.status.value.lower() == row["outcome"] and board.is_solved() == row["completed"],
        label,
    )
    if row["completed"]:
        require(
            row["completion_dialog"] and by_revision[len(decisions)]["completion_dialog"], label
        )


def audit(rows: list[dict], puzzles: list[dict], design: dict) -> dict:
    history = OUT.parent / "phase8b/benchmark.json"
    require(sha256_file(history) == design["history_sha256"], "Prior browser inventory changed")
    require(
        sha256_file(ROOT / "src/puzzle_pilot/api/excluded.txt") == design["exclusions_sha256"],
        "Consumed puzzle exclusions changed",
    )
    previous = read_json(history)
    blocked = EXCLUDED.union(r["fingerprint"] for r in previous["episodes"])
    require(Counter(p["size"] for p in puzzles) == {n: 20 for n in range(4, 9)}, "Size quotas")
    keys = {puzzle_fingerprint(p["regions"]) for p in puzzles}
    require(len(keys) == 100 and not keys & blocked, "Unexpected canonical duplicates or overlap")
    require(schedule(puzzles) == design["jobs"], "Job schedule changed")
    sessions = set()
    matched = 0
    replayed = 0
    for job, row in zip(design["jobs"], rows, strict=True):
        p = puzzles[job["slot"]]
        label = job["episode_id"]
        require(
            all(job[k] == row[k] for k in ("episode_id", "mode", "sampling_seed"))
            and row["seed"] == p["seed"]
            and row["size"] == p["size"]
            and puzzle_fingerprint(p["regions"]) == job["fingerprint"],
            label,
        )
        if row["puzzle_id"]:
            require(row["puzzle_id"] not in sessions, label)
            sessions.add(row["puzzle_id"])
        same = (
            row["fingerprint"] == p["fingerprint"]
            and row["observations"]
            and row["observations"][0]["regions"] == p["regions"]
        )
        if same:
            matched += 1
        else:
            require(category(row) == "automation_failures" and not row["attempted_clicks"], label)
        if category(row) in {"completed", "neural_dead_ends"}:
            replay(row, p)
            replayed += 1
    return dict(
        episodes=len(rows),
        distinct_sessions=len(sessions),
        matched_layouts=matched,
        canonical_puzzles=len(keys),
        terminal_replays=replayed,
        decisions=sum(len(r["decisions"]) for r in rows),
        verified_clicks=sum(r["confirmed_placements"] for r in rows),
    )


def export(rows: list[dict]) -> None:
    with (OUT / "per_episode.csv").open("w", encoding="utf8", newline="") as stream:
        fields = [k for k, v in rows[0].items() if not isinstance(v, (list, dict))]
        extras = ["category", "expanded", "backtracks", "evaluations", "budget", "status"]
        writer = csv.DictWriter(stream, fieldnames=fields + extras)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: row[k] for k in fields}
                | {"category": category(row)}
                | {k: row["planning"].get(k) for k in extras[1:]}
            )
    with (OUT / "per_decision.jsonl").open("w", encoding="utf8") as stream:
        for r in rows:
            for d in r["decisions"]:
                stream.write(json.dumps(d, allow_nan=False) + "\n")
    traces = OUT / "traces"
    traces.mkdir(exist_ok=True)
    for label in [*MODES, "dead-end"]:
        candidates = [
            r
            for r in rows
            if (
                category(r) == "neural_dead_ends"
                if label == "dead-end"
                else r["mode"] == label and r["completed"]
            )
        ]
        if candidates:
            example = max(candidates, key=lambda r: (bool(r["artifacts"]), r["size"]))
            write_json(traces / (label + ".json"), example)


def main() -> None:
    design = read_json(OUT / "protocol.json")
    benchmark = read_json(OUT / "benchmark.json")
    rows = benchmark["episodes"]
    require(sha256_file(OUT / "protocol.json") == benchmark["protocol"], "Protocol mismatch")
    require(
        sha256_file(OUT / "puzzle_inventory.json") == design["inventory_sha256"],
        "Inventory mismatch",
    )
    require(benchmark["actor_identity_after"] == design["models"], "Changed models")
    verification = audit(rows, read_json(OUT / "puzzle_inventory.json"), design)
    for job, row in zip(design["jobs"], rows, strict=True):
        saved = read_json(OUT / "progress" / (job["episode_id"] + ".json"))
        require(
            saved == dict(protocol=benchmark["protocol"], job=job, result=row),
            f"Checkpoint mismatch {job['episode_id']}",
        )
    verification["checkpoint_matches"] = len(rows)
    summary = {}
    for mode in MODES:
        attempts = [r for r in rows if r["mode"] == mode]
        summary[mode] = dict(
            overall=summarize(attempts),
            sizes={n: summarize([r for r in attempts if r["size"] == n]) for n in range(4, 9)},
        )
    pairs, uncertainty = comparisons(rows, design)
    export(rows)
    for name, data in (("summary", summary), ("comparison", pairs), ("uncertainty", uncertainty)):
        write_json(OUT / f"{name}.json", data)
    with (OUT / "per_episode.csv").open(encoding="utf8", newline="") as stream:
        for row, record in zip(rows, csv.DictReader(stream), strict=True):
            require(
                record["episode_id"] == row["episode_id"] and record["outcome"] == row["outcome"],
                "CSV mismatch",
            )
    with (OUT / "per_decision.jsonl").open(encoding="utf8") as stream:
        decisions = (d for r in rows for d in r["decisions"])
        for expected, line in zip(decisions, stream, strict=True):
            require(expected == json.loads(line), "Decision export mismatch")
    verification["source_changes_since_freeze"] = [
        name
        for name, digest in design["source"].items()
        if not (ROOT / name).is_file() or sha256_file(ROOT / name) != digest
    ]
    protected = OUT / "protected.json"
    if protected.exists():
        before = read_json(protected)
        changed = [
            key
            for key, digest in before.items()
            if not (ROOT / key).is_file() or sha256_file(ROOT / key) != digest
        ]
        require(not changed, f"Protected files differ {changed}")
        verification["protected_sha256_matches"] = len(before)
    verification.update(
        models=benchmark["actor_identity_after"],
        optimizer_updates=0,
        optimizer_evidence="Inference-only execution path, no optimizer constructed",
        tensor_matches={
            k: v["tensor"] == design["models"][k]["tensor"]
            for k, v in benchmark["actor_identity_after"].items()
        },
        parameter_changes=0,
        peak_process_mib=benchmark["peak_process_mib"],
        last_matrix_seconds=benchmark["last_matrix_seconds"],
        last_run_seconds=benchmark["last_run_seconds"],
        hashes={
            p.name: sha256_file(p)
            for p in OUT.iterdir()
            if p.is_file()
            and p.suffix in {".json", ".csv", ".jsonl"}
            and p.name != "verification.json"
        },
    )
    write_json(OUT / "verification.json", verification)
    for mode, data in summary.items():
        group = data["overall"]
        print(mode, group["completed"], "/", group["attempted"])


if __name__ == "__main__":
    main()

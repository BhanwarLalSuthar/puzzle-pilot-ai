"""Matched search measurements, verification, and deployment selection."""

from collections import Counter
from dataclasses import asdict, replace
from statistics import mean, median
from time import perf_counter

import numpy as np

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.search import Limits, Policy, SearchConfig, Status, search
from puzzle_pilot.search.types import Stats

from .uncertainty import PuzzleBootstrap, wilson

COUNTS = {4: 40, 5: 60, 6: 100, 7: 150, 8: 150}
REFERENCES = ("V2-D greedy", "RL-P2 greedy", "classical")
FALLBACK = "neural then classical"
LIMITS = Limits(expanded=10_000, generated=50_000, evaluations=10_000, table_capacity=10_000)
TARGETS = dict(solve_rate=0.99, median_ms=500, p95_ms=2000)
MODES = ("cpu", "count")


def configurations() -> dict:
    """Pin the existing search implementations and their strategy arguments."""
    cases = {}
    for model in ("V2-D", "RL-P2"):
        for label, strategy, settings in (
            ("greedy", "greedy", {}),
            ("top-2", "top_k", {"k": 2}),
            ("top-3", "top_k", {"k": 3}),
            ("beam-2", "beam", {"width": 2}),
            ("beam-4", "beam", {"width": 4}),
            ("beam-8", "beam", {"width": 8}),
            ("full", "full", {}),
            ("hybrid", "hybrid", {}),
        ):
            cases[f"{model} {label}"] = dict(model=model, strategy=strategy, **settings)
    return cases | {"classical": dict(model=None, strategy="classical")}


class TimedRanking:
    """Measure the production ranking call, including transfer and score ordering."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.name = policy.name
        self.seconds = 0.0

    def rank_batch(self, observations):
        start = perf_counter()
        try:
            return self.policy.rank_batch(observations)
        finally:
            self.seconds += perf_counter() - start


def verify_solution(board: PuzzleBoard, actions: tuple[int, ...]) -> bool:
    """Replay through the original engine on a fresh copy."""
    replay = board.copy()
    for action in actions:
        replay.place_queen(*divmod(action, board.size))
    return replay.is_solved()


def measure(board, spec, policies, *, seconds=2.0, cache=True, trace=False):
    before = board.regions.tobytes(), board.queens.tobytes()
    model = spec["model"]
    ranking = TimedRanking(policies[model]) if model else None
    config = SearchConfig(
        **{k: v for k, v in spec.items() if k != "model"},
        limits=replace(LIMITS, seconds=seconds),
        cache=cache and model is not None,
        trace=trace,
    )
    start = perf_counter()
    stats = asdict(Stats())
    status, budget, actions, events, error = "ERROR", None, (), (), None
    invalid = 0
    verified = False
    try:
        result = search(board, config, ranking)
        status, budget, actions, events = result.status, result.budget, result.actions, result.trace
        stats = asdict(result.stats)
        if status == Status.SOLVED:
            verified = verify_solution(board, actions)
            if not verified:
                raise ValueError("Returned path did not solve the original board")
    except Exception as exc:
        invalid = int(isinstance(exc, ValueError) and str(exc).startswith("Cannot place a queen"))
        status, error = "ERROR", f"{type(exc).__name__}: {exc}"
    if before != (board.regions.tobytes(), board.queens.tobytes()):
        raise RuntimeError("Search mutated its input board")
    return dict(
        **stats,
        status=status,
        budget=budget,
        actions=actions,
        verified=verified,
        invalid=invalid,
        error=error,
        latency_ms=(perf_counter() - start) * 1000,
        ranking_ms=ranking.seconds * 1000 if ranking else 0.0,
    ), events


def fallback(board, primary, policies):
    """Use a half-second neural attempt and spend the remaining time on classical MRV."""
    start = perf_counter()
    neural, _ = measure(board, primary, policies, seconds=0.5)
    eligible = neural["status"] in (Status.BUDGET_EXHAUSTED, Status.RESTRICTED_SEARCH_EXHAUSTED)
    initial = dict(neural)
    if eligible:
        remaining = max(0, 2 - (perf_counter() - start))
        classical, _ = measure(board, configurations()["classical"], policies, seconds=remaining)
        initial.update(classical)
        for field in asdict(Stats()):
            operation = max if field in ("max_depth", "max_frontier") else sum
            initial[field] = operation((neural[field], classical[field]))
        initial["ranking_ms"] = neural["ranking_ms"]
        initial["invalid"] += neural["invalid"]
    return initial | dict(
        neural_status=neural["status"],
        neural_solved=neural["verified"],
        fallback_invoked=eligible,
        fallback_recovered=eligible and initial["verified"],
        latency_ms=(perf_counter() - start) * 1000,
    )


def latency(values) -> dict:
    return (
        dict(
            mean_ms=mean(values),
            median_ms=median(values),
            p95_ms=float(np.percentile(values, 95)),
            max_ms=max(values),
        )
        if values
        else dict.fromkeys(("mean_ms", "median_ms", "p95_ms", "max_ms"))
    )


def summarize(rows: list[dict]) -> dict:
    solved = sum(r["verified"] for r in rows)
    sizes = {}
    for n in sorted({r["size"] for r in rows}):
        group = [r for r in rows if r["size"] == n]
        count = sum(r["verified"] for r in group)
        sizes[str(n)] = dict(
            solved=count,
            attempted=len(group),
            solve_rate=count / len(group),
            wilson_ci95=wilson(count, len(group)),
            latency=latency([r["latency_ms"] for r in group]),
        )
    return dict(
        attempted=len(rows),
        solved=solved,
        solve_rate=solved / len(rows),
        macro_solve_rate=mean(s["solve_rate"] for s in sizes.values()),
        wilson_ci95=wilson(solved, len(rows)),
        per_size=sizes,
        status=dict(Counter(r["status"] for r in rows)),
        budget=dict(Counter(r["budget"] for r in rows if r["budget"] is not None)),
        latency=latency([r["latency_ms"] for r in rows]),
        successful_latency=latency([r["latency_ms"] for r in rows if r["verified"]]),
        total_attempt_seconds=sum(r["latency_ms"] for r in rows) / 1000,
        totals={
            field: (max if field.startswith("max_") else sum)(r[field] for r in rows)
            for field in asdict(Stats())
        },
        **{
            field: sum(r.get(field, 0) for r in rows)
            for field in (
                "ranking_ms",
                "invalid",
                "neural_solved",
                "fallback_invoked",
                "fallback_recovered",
            )
        },
    )


def select(summaries: dict, specs: dict) -> dict:
    """Rank qualifying configurations first, then apply the frozen ordering."""
    selected = {}
    for group, strategies in {
        "A": {"greedy"},
        "B": {"top_k", "beam"},
        "C": {"full", "hybrid"},
        "D": {"greedy", "top_k", "beam", "full", "hybrid", "classical"},
    }.items():

        def order(name):
            values = summaries[name]
            times = values["latency"]
            return (-values["solved"], times["p95_ms"], times["median_ms"], name)

        def meets(name):
            values = summaries[name]
            return (
                values["solve_rate"] >= TARGETS["solve_rate"]
                and values["invalid"] == 0
                and not values["status"].get("ERROR")
                and not values["status"].get("PROVEN_UNSOLVABLE")
                and values["latency"]["median_ms"] < TARGETS["median_ms"]
                and values["latency"]["p95_ms"] < TARGETS["p95_ms"]
            )

        names = sorted(
            (name for name, s in specs.items() if s["strategy"] in strategies), key=order
        )
        eligible = [name for name in names if meets(name)]
        selected[group] = dict(strategy=(eligible or names)[0], meets_targets=bool(eligible))
    return selected


def paired(rows: dict, comparisons: list, seed: int, resamples: int = 10000) -> dict:
    """Estimate paired differences in the scheduled population, including failures."""
    indexed = {name: {r["puzzle"]: r for r in records} for name, records in rows.items()}
    sizes = {key: row["size"] for key, row in next(iter(indexed.values())).items()}
    bootstrap = PuzzleBootstrap(sizes, seed=seed, resamples=resamples)
    for name, records in indexed.items():
        if len(records) != len(rows[name]) or {k: v["size"] for k, v in records.items()} != sizes:
            raise ValueError("Expected a single matched outcome for each puzzle and size")
    results = {}
    for a, b in comparisons:
        fields = {}
        for metric in ("verified", "latency_ms", "expanded", "backtracks", "ranking_ms"):
            stats = bootstrap.paired(
                {k: float(v[metric]) for k, v in indexed[a].items()},
                {k: float(v[metric]) for k, v in indexed[b].items()},
            )
            del stats["pairs"]
            fields[metric] = stats
        results[f"{a} minus {b}"] = fields
    return results


def comparisons() -> list[tuple[str, str]]:
    return (
        [(f"{name} hybrid", "classical") for name in ("V2-D", "RL-P2")]
        + [(f"RL-P2 {mode}", f"V2-D {mode}") for mode in ("top-2", "top-3", "greedy", "hybrid")]
        + [
            (f"{name} {a}", f"{name} {b}")
            for name in ("V2-D", "RL-P2")
            for a, b in (
                ("full", "hybrid"),
                ("top-3", "top-2"),
                ("beam-4", "beam-2"),
                ("beam-8", "beam-4"),
                ("beam-8", "beam-2"),
            )
        ]
    )

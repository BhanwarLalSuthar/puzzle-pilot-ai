"""Measure candidate and solver-accepted layouts under matched generation budgets."""

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from statistics import mean, median

import numpy as np

from .generator import PuzzleGenerator

STRATEGIES = {
    "standard": {"mode": "standard"},
    "delayed": {"mode": "delayed"},
    **{f"delay_{p}": {"mode": "delayed", "delayed_fraction": p / 100} for p in (20, 30, 40, 50)},
    "balanced": {"mode": "balanced"},
    "mutation": {"mode": "mutation", "mutation_attempts": 8},
}


def _distribution(layouts: list[tuple[int, ...]]) -> dict:
    singleton = [sizes.count(1) for sizes in layouts]
    return {
        "layouts": len(layouts),
        "mean_singletons": mean(singleton) if singleton else None,
        "median_singletons": median(singleton) if singleton else None,
        "singleton_histogram": dict(sorted(Counter(singleton).items())),
        "zero_singleton_fraction": singleton.count(0) / len(singleton) if singleton else None,
        "mean_region_size_sd": mean(float(np.std(sizes)) for sizes in layouts) if layouts else None,
        "mean_largest_region_fraction": mean(max(sizes) / sum(sizes) for sizes in layouts)
        if layouts
        else None,
    }


def compare_strategies(
    *,
    attempts: int,
    seconds: float,
    seeds: tuple[int, ...],
    exclude: set[str],
    progress: Callable[[str], None] = print,
) -> dict:
    """Compare independently seeded candidates and deduplicate across each mode's seeds."""
    rows = []
    for size in (5, 6, 7, 8):
        for name, options in STRATEGIES.items():
            seen = set(exclude)
            outcomes = []
            candidates: list[tuple[int, ...]] = []
            puzzles = []
            for seed in seeds:
                batch = PuzzleGenerator(seed, **options).generate_batch(
                    attempts,
                    size=size,
                    max_attempts=attempts,
                    max_seconds=seconds,
                    exclude_fingerprints=seen,
                    observe_candidate=candidates.append,
                )
                outcomes.append(asdict(batch.stats) | {"seed": seed, "stop": batch.stop_reason})
                puzzles.extend(batch.puzzles)
                seen.update(p.metrics.fingerprint for p in batch.puzzles)
            total = sum(r["attempts"] for r in outcomes)
            elapsed = sum(r["elapsed_seconds"] for r in outcomes)
            duplicates = sum(r["duplicate_rejections"] for r in outcomes)
            rows.append(
                {
                    "size": size,
                    "strategy": name,
                    "options": options,
                    "by_seed": outcomes,
                    "candidates": total,
                    "accepted": len(puzzles),
                    "seconds": elapsed,
                    "acceptance_rate": len(puzzles) / total if total else None,
                    "accepted_per_second": len(puzzles) / elapsed if elapsed else None,
                    "duplicates": duplicates,
                    "duplicate_rate": duplicates / total if total else None,
                    "candidate_layouts": _distribution(candidates),
                    "accepted_layouts": _distribution([p.metrics.region_sizes for p in puzzles]),
                    "median_uniqueness_nodes": median(
                        p.metrics.uniqueness_stats.nodes_visited for p in puzzles
                    )
                    if puzzles
                    else None,
                    "median_uniqueness_backtracks": median(
                        p.metrics.uniqueness_stats.backtracks for p in puzzles
                    )
                    if puzzles
                    else None,
                }
            )
            progress(f"{size}x{size} {name:>8} | {len(puzzles)}/{total} accepted | {elapsed:.2f}s")
    return {
        "seeds": seeds,
        "attempts_per_seed": attempts,
        "seconds_per_seed": seconds,
        "prior_exclusions": len(exclude),
        "rows": rows,
    }

"""Measure CPU sample preparation on small fixed-seed puzzle batches."""

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import median
from time import perf_counter

REPEATS = 15
PUZZLES = 3
STRATIFIED_COUNT = 12


def _median_ms_per_puzzle[T](items: Sequence[T], work: Callable[[T], object]) -> float:
    """Warm up once, then take the median of repeated passes over the same batch."""
    for item in items:
        work(item)
    durations = []
    for _ in range(REPEATS):
        start = perf_counter()
        for item in items:
            work(item)
        durations.append((perf_counter() - start) * 1000 / len(items))
    return median(durations)


def main() -> None:
    """Measure operations independently from puzzle generation and verification."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data import (
        VerifiedSolution,
        build_targets,
        encode_state,
        stratified_samples,
        trajectory_samples,
        validate_sample,
    )
    from puzzle_pilot.environment import decode_action
    from puzzle_pilot.generation import PuzzleGenerator

    print(f"Up to {PUZZLES} unique puzzles per size, seed 42 + size, {REPEATS} timed passes.")
    print("Times are medians in ms per puzzle. Validation includes board semantics.")
    print("Generation includes the generator's solver checks. Verify rechecks a prepared layout.")
    print("Trajectory emits N samples; stratified emits 12. Rates are samples/second.")
    print(
        "size puzzles gen_ms verify_ms features_ms targets_ms validate_ms "
        "traj_ms strat_ms traj_rate strat_rate bytes"
    )
    sizes = []
    for size in range(4, 9):
        batch = PuzzleGenerator(seed=42 + size).generate_batch(
            PUZZLES, size=size, max_attempts=300, max_seconds=5
        )
        if not batch.complete:
            print(
                f"# {size}x{size} setup incomplete: {batch.stop_reason}, "
                f"{batch.stats.attempts} attempts"
            )
        if not batch.puzzles:
            continue
        solutions = [VerifiedSolution.from_generated(p) for p in batch.puzzles]
        verify = _median_ms_per_puzzle(batch.puzzles, VerifiedSolution.from_generated)
        observed = []
        for index, solution in enumerate(solutions):
            depth = 1 + index % (size - 1)
            board = solution.empty_board()
            for action in solution.action_ids[:depth]:
                board.place_queen(*decode_action(action, size))
            observed.append((board, solution, trajectory_samples(solution)[depth]))

        features = _median_ms_per_puzzle(observed, lambda item: encode_state(item[0]))
        targets = _median_ms_per_puzzle(observed, lambda item: build_targets(*item[:2]))
        validation = _median_ms_per_puzzle(observed, lambda item: validate_sample(item[2], item[0]))
        trajectory = _median_ms_per_puzzle(solutions, trajectory_samples)
        stratified = _median_ms_per_puzzle(
            solutions, lambda solution: stratified_samples(solution, STRATIFIED_COUNT, seed=42)
        )
        payload = observed[0][2].payload_bytes
        sizes.append((size, payload))
        gen_ms = median(p.metrics.elapsed_seconds for p in batch.puzzles) * 1000
        print(
            f"{size} {len(solutions)} {gen_ms:.3f} {verify:.3f} {features:.3f} "
            f"{targets:.3f} {validation:.3f} {trajectory:.3f} {stratified:.3f} "
            f"{1000 * size / trajectory:.0f} {1000 * STRATIFIED_COUNT / stratified:.0f} {payload}"
        )

    print("\nRaw NumPy payload in decimal MB, excluding Python objects and storage overhead.")
    print("size 10,000 100,000 1,000,000")
    for size, payload in sizes:
        print(f"{size} {payload * 0.01:.2f} {payload * 0.1:.1f} {payload:,.0f}")


if __name__ == "__main__":
    main()

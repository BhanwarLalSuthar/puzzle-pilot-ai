"""Generate and render one seeded puzzle for each size from four through eight."""

import sys
from pathlib import Path


def main() -> None:
    """Show real generation results and continue past exhausted sizes."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.environment import render_board
    from puzzle_pilot.generation import GenerationExhausted, PuzzleGenerator

    generator = PuzzleGenerator(seed=42)
    for size in range(4, 9):
        print(f"\n{size}x{size} (stream seed 42)")
        try:
            puzzle = generator.generate(size, max_attempts=300)
        except GenerationExhausted as exc:
            print(f"Generation incomplete: {exc}")
            continue
        metrics = puzzle.metrics
        print(f"Empty playable board / region layout:\n{render_board(puzzle.board)}")
        solved = puzzle.expert.board
        if solved is None:
            raise RuntimeError("Expected an expert solution for a generated puzzle")
        print(f"Verified expert solution:\n{render_board(solved)}")
        print(f"Action IDs: {[action.action_id for action in puzzle.expert.actions]}")
        print(f"Unique: {metrics.is_unique}, bounded count: {metrics.bounded_solution_count}")
        print(f"Fingerprint: {metrics.fingerprint}")
        print(
            f"Attempts: {metrics.attempts}, candidate seed: {puzzle.metadata.candidate_seed}, "
            f"elapsed: {metrics.elapsed_seconds:.3f}s"
        )
        print(
            f"Region sizes: {metrics.region_sizes}, min={metrics.min_region_size}, "
            f"max={metrics.max_region_size}, mean={metrics.mean_region_size:.2f}, "
            f"std={metrics.std_region_size:.2f}, singletons={metrics.singleton_regions}"
        )
        stats = metrics.uniqueness_stats
        print(
            f"Uniqueness search ({metrics.solver_strategy}, forward={metrics.forward_checking}): "
            f"nodes={stats.nodes_visited}, placements={stats.placements_attempted}, "
            f"backtracks={stats.backtracks}, pruned={stats.pruned_branches}, "
            f"forced={stats.forced_nodes}, candidate columns={stats.candidate_columns}"
        )


if __name__ == "__main__":
    main()

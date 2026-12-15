"""Show expert search and bounded counting on four deterministic puzzle states."""

import sys
from pathlib import Path

ORIGINAL_LAYOUT = (
    (0, 0, 1, 1),
    (0, 2, 2, 1),
    (3, 2, 2, 1),
    (3, 3, 3, 1),
)
CORRECTED_LAYOUT = (*ORIGINAL_LAYOUT[:-1], (3, 3, 2, 1))


def main() -> None:
    """Display search results using the local checkout."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.environment import PuzzleBoard, render_board
    from puzzle_pilot.solvers import BacktrackingSolver

    partial = PuzzleBoard(CORRECTED_LAYOUT)
    partial.place_queen(2, 0)
    cases = [
        ("Original Phase 1 layout", PuzzleBoard(ORIGINAL_LAYOUT)),
        ("Corrected Phase 1 layout", PuzzleBoard(CORRECTED_LAYOUT)),
        ("Multiple solutions (row regions)", PuzzleBoard([[row] * 4 for row in range(4)])),
        ("Corrected layout with queen at (2, 0)", partial),
    ]
    solver = BacktrackingSolver()
    for title, board in cases:
        initial = board.queens
        print(f"\n{title}\n{render_board(board)}")
        print(f"Strategy: {solver.strategy.value}, forward checking: {solver.forward_checking}")
        result = solver.solve(board)
        count = solver.count_solutions(board)
        print(f"Solution exists: {result.found}")
        print(f"Bounded solution count (limit 2): {'at least 2' if count == 2 else count}")
        print(f"Unique solution: {count == 1}")
        print(f"Placement sequence: {[(action.row, action.col) for action in result.actions]}")
        print(f"Encoded expert actions: {[action.action_id for action in result.actions]}")
        if result.board is not None:
            print(f"Solved board:\n{render_board(result.board)}")
            replay = board.copy()
            for action in result.actions:
                replay.place_queen(action.row, action.col)
            if not replay.is_solved() or not (replay.queens == result.board.queens).all():
                raise RuntimeError("Expert actions did not reproduce the solved board")
        stats = result.stats
        print(
            f"Search stats: nodes={stats.nodes_visited}, placements={stats.placements_attempted}, "
            f"backtracks={stats.backtracks}, pruned={stats.pruned_branches}, "
            f"depth={stats.max_depth}, seconds={stats.elapsed_seconds:.6f}"
        )
        unchanged = bool((board.queens == initial).all())
        print(f"Input board unchanged: {unchanged}")
        if not unchanged:
            raise RuntimeError("Expert search changed the input board")


if __name__ == "__main__":
    main()

"""Demonstrate placement, rejection, completion and reset on 4x4 layouts."""

import sys
from pathlib import Path


def main() -> None:
    """Run from a source checkout using the project interpreter."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.environment import GameStatus, PuzzleBoard, render_board

    layout = [[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 3, 1]]
    solution = [(0, 1), (1, 3), (2, 0), (3, 2)]
    original = PuzzleBoard(layout)
    print("Original layout (+ marks legal placements)")
    print(render_board(original, show_legal_moves=True))
    print(f"Initial valid moves: {original.get_valid_moves()}")

    first, *remaining = solution
    original.place_queen(*first)
    print(f"Placed {first}")
    print(render_board(original, show_legal_moves=True))
    print(f"Updated action mask (0/1): {original.get_action_mask().astype(int).tolist()}")

    before = original.queens
    try:
        original.place_queen(*first)
    except ValueError as exc:
        print(f"Rejected duplicate placement: {exc}")
    else:
        raise RuntimeError("Expected duplicate placement to be rejected")
    unchanged = bool((original.queens == before).all())
    print(f"State preserved: {unchanged}")
    if not unchanged:
        raise RuntimeError("Rejected action changed the board")

    for move in remaining[:-1]:
        original.place_queen(*move)
        print(f"Placed {move}")
    last = remaining[-1]
    try:
        original.place_queen(*last)
    except ValueError:
        print(f"Original layout rejected supplied last move {last}: region 3 already has a queen")
    else:
        raise RuntimeError("Expected the original layout to reject the supplied last move")
    print(f"Original board status: {original.status.value}")

    layout[3][2] = 2
    variant = PuzzleBoard(layout)
    print("One-cell variant: region at (3, 2) changes from 3 to 2")
    for move in solution:
        variant.place_queen(*move)
    print(f"Accepted placements: {solution}")
    print(render_board(variant))
    print(f"Final status: {variant.status.value}")
    if variant.status is not GameStatus.SOLVED:
        raise RuntimeError("Expected the variant to be solved")

    variant.reset()
    print(f"After reset: {variant.status.value}, {variant.queen_count} queens")
    print(render_board(variant))


if __name__ == "__main__":
    main()

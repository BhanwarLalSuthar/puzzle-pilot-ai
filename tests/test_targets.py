"""Policy targets represent all and only solutions extending a partial state."""

import numpy as np
import pytest

from puzzle_pilot.data import VerifiedSolution, build_targets, random_subset_samples
from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.generation import PuzzleGenerator
from puzzle_pilot.solvers import BacktrackingSolver
from test_solution_counting import reference_count


@pytest.mark.parametrize("depth", range(4))
def test_uniform_remaining_targets(verified_solution: VerifiedSolution, depth: int) -> None:
    board = verified_solution.empty_board()
    actions = (1, 7, 8, 14)
    for action in actions[:depth]:
        board.place_queen(*decode_action(action, 4))
    targets = build_targets(board, verified_solution)
    assert tuple(np.flatnonzero(targets.correct_action_mask)) == actions[depth:]
    expected = np.zeros(16, dtype=np.float32)
    expected[list(actions[depth:])] = 1 / (4 - depth)
    np.testing.assert_array_equal(targets.target_distribution, expected)
    if depth == 0:
        assert targets.legal_action_mask[0] and not targets.target_distribution[0]
    assert targets.target_distribution.sum() == pytest.approx(1)


def test_every_legal_extension_of_all_subsets_against_independent_search(
    verified_solution: VerifiedSolution,
) -> None:
    layout = verified_solution.empty_board().regions.tolist()
    for sample in random_subset_samples(verified_solution, 15, seed=5):
        placed = tuple(divmod(action, 4) for action in sample.state_id.placed_action_ids)
        for legal in np.flatnonzero(sample.legal_action_mask):
            completions = reference_count(layout, (*placed, divmod(int(legal), 4)))
            assert bool(sample.correct_action_mask[legal]) == (completions == 1)


def test_off_solution_terminal_and_incompatible_states(verified_solution: VerifiedSolution) -> None:
    board = verified_solution.empty_board()
    board.place_queen(0, 0)
    with pytest.raises(ValueError, match="outside the verified solution"):
        build_targets(board, verified_solution)
    board.reset()
    for action in verified_solution.action_ids:
        board.place_queen(*decode_action(action, 4))
    with pytest.raises(ValueError, match="terminal"):
        build_targets(board, verified_solution)
    for layout in (np.rot90(board.regions), [[row] * 5 for row in range(5)]):
        with pytest.raises(ValueError, match="same oriented"):
            build_targets(PuzzleBoard(layout), verified_solution)


@pytest.mark.parametrize(
    "actions", [(1,), (1, 1, 8, 14), (True, 7, 8, 14), (1, 7, 8, 16), (0, 7, 8, 14)]
)
def test_rejects_invalid_solutions(corrected_board: PuzzleBoard, actions: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        VerifiedSolution(corrected_board, actions)
    assert corrected_board.queen_count == 0


def test_rejects_multiple_solution_puzzles_and_nonempty_verification() -> None:
    puzzle = PuzzleGenerator(42).generate(4, require_unique=False, max_attempts=1)
    with pytest.raises(ValueError, match="uniquely solvable"):
        VerifiedSolution.from_generated(puzzle)
    with pytest.raises(ValueError, match="uniquely solvable"):
        VerifiedSolution(puzzle.board, [action.action_id for action in puzzle.expert.actions])
    puzzle.board.place_queen(0, 0)
    with pytest.raises(ValueError, match="empty"):
        VerifiedSolution(puzzle.board, (1, 7, 8, 14))


def test_targets_reuse_one_puzzle_verification(
    corrected_board: PuzzleBoard, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = BacktrackingSolver.has_unique_solution
    calls = []

    def tracked(solver: BacktrackingSolver, board: PuzzleBoard) -> bool:
        calls.append(board.queen_count)
        return original(solver, board)

    monkeypatch.setattr(BacktrackingSolver, "has_unique_solution", tracked)
    solution = VerifiedSolution(corrected_board, (1, 7, 8, 14))
    assert len(random_subset_samples(solution, 15, seed=14)) == 15
    assert calls == [0]

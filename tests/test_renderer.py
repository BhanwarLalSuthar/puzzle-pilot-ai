"""Plain ASCII rendering of board state and original region labels."""

from puzzle_pilot.environment import PuzzleBoard, render_board


def test_render_placed_queen_and_legal_moves(original_layout: list[list[int]]) -> None:
    board = PuzzleBoard(original_layout)
    board.place_queen(0, 1)
    rendered = render_board(board, show_legal_moves=True)
    assert rendered.isascii()
    assert [line.split() for line in rendered.splitlines()] == [
        ["0", "1", "2", "3"],
        ["0:", "0", "0Q", "1", "1"],
        ["1:", "0", "2", "2", "1+"],
        ["2:", "3+", "2", "2+", "1+"],
        ["3:", "3+", "3", "3+", "1+"],
    ]
    assert "+" not in render_board(board)


def test_renderer_preserves_original_labels_and_multi_digit_indices() -> None:
    board = PuzzleBoard([[900 + row] * 11 for row in range(11)])
    lines = render_board(board).splitlines()
    assert lines[0].split()[-1] == "10"
    assert lines[-1].split() == ["10:"] + ["910"] * 11

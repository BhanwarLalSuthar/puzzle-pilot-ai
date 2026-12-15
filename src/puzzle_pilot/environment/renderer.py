"""ASCII views of the puzzle state."""

from .board import PuzzleBoard


def render_board(board: PuzzleBoard, *, show_legal_moves: bool = False) -> str:
    """Render original region IDs with Q for a queen or + for a legal placement."""
    regions = board.regions
    queens = board.queens
    legal = board.get_action_mask().reshape(regions.shape) if show_legal_moves else None
    index_width = len(str(board.size - 1))
    labels = tuple(map(str, board.region_ids))
    cell_width = max(index_width, max(map(len, labels)) + 1)
    column_header = " ".join(f"{col:>{cell_width}}" for col in range(board.size))
    lines = [" " * (index_width + 2) + column_header]
    for row in range(board.size):
        cells = []
        for col in range(board.size):
            marker = (
                "Q" if queens[row, col] else "+" if legal is not None and legal[row, col] else ""
            )
            cell = labels[regions[row, col]] + marker
            cells.append(f"{cell:>{cell_width}}")
        lines.append(f"{row:>{index_width}}: " + " ".join(cells))
    return "\n".join(lines)

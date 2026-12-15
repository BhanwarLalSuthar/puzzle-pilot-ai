"""Row-major encoding for placement actions."""

from .rules import is_integer, require_coordinate


def _validate_size(board_size: int) -> int:
    if not is_integer(board_size) or board_size <= 0:
        raise ValueError("Board size must be a positive integer")
    return int(board_size)


def encode_action(row: int, col: int, board_size: int) -> int:
    """Encode a cell as row * board_size + col, raising ValueError on invalid input."""
    size = _validate_size(board_size)
    require_coordinate(row, col, size)
    return int(row) * size + int(col)


def decode_action(action_id: int, board_size: int) -> tuple[int, int]:
    """Decode an integer action ID, raising ValueError outside [0, board_size²)."""
    size = _validate_size(board_size)
    if not is_integer(action_id) or not 0 <= int(action_id) < size**2:
        raise ValueError(f"Invalid action ID {action_id} for a {size}x{size} board")
    return divmod(int(action_id), size)

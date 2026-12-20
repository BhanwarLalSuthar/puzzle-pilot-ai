"""Keep session history independent of generation metadata and player notes."""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from secrets import randbits

from puzzle_pilot.environment import PuzzleBoard, rules
from puzzle_pilot.generation import PuzzleGenerator

EXCLUDED = frozenset(Path(__file__).with_name("excluded.txt").read_text("ascii").splitlines())
if len(EXCLUDED) != 1550:
    raise RuntimeError("Incomplete benchmark exclusion list.")


def generate_board(size: int, seed: int | None) -> PuzzleBoard:
    """Drop all solution metadata at the generator boundary."""
    stream = seed if seed is not None else randbits(64)
    # Try fewer singleton regions first, then use the standard fast path.
    if size >= 6:
        first = PuzzleGenerator(stream, mode="delayed", delayed_fraction=0.25).generate_batch(
            1, size=size, max_attempts=8, require_unique=True, exclude_fingerprints=EXCLUDED
        )
        if first.complete:
            return first.puzzles[0].board
    batch = PuzzleGenerator(stream).generate_batch(
        1, size=size, max_attempts=248, require_unique=True, exclude_fingerprints=EXCLUDED
    )
    if not batch.complete:
        raise RuntimeError("Could not generate a unique puzzle. Try another seed.")
    return batch.puzzles[0].board


def conflict(board: PuzzleBoard, row: int, col: int) -> str:
    """Explain only conflicts visible in the current position."""
    queens = board.queens
    if rules.row_conflicts(queens)[row, col]:
        return "There’s already a queen in this row."
    if rules.column_conflicts(queens)[row, col]:
        return "There’s already a queen in this column."
    if rules.adjacent_conflicts(queens)[row, col]:
        return "Queens can’t touch, even diagonally."
    return "There’s already a queen in this region."


def history() -> deque[PuzzleBoard]:
    return deque(maxlen=256)


@dataclass
class Game:
    """Publish a new revision only after an accepted change."""

    board: PuzzleBoard
    revision: int = 0
    moves: int = 0
    undos: int = 0
    past: deque[PuzzleBoard] = field(default_factory=history)
    future: deque[PuzzleBoard] = field(default_factory=history)
    last_seen: float = 0

    def toggle(self, row: int, col: int) -> None:
        if not (0 <= row < self.board.size and 0 <= col < self.board.size):
            raise ValueError("Choose a square inside the board.")
        updated = self.board.copy()
        if updated.queens[row, col]:
            updated.remove_queen(row, col)
        else:
            try:
                updated.place_queen(row, col)
            except ValueError as exc:
                raise ValueError(conflict(self.board, row, col)) from exc
        self.past.append(self.board)
        self.board = updated
        self.future.clear()
        self.moves += 1
        self.revision += 1

    def undo(self) -> None:
        if not self.past:
            raise ValueError("Nothing to undo.")
        self.future.append(self.board)
        self.board = self.past.pop()
        self.undos += 1
        self.revision += 1

    def redo(self) -> None:
        if not self.future:
            raise ValueError("Nothing to redo.")
        self.past.append(self.board)
        self.board = self.future.pop()
        self.revision += 1

    def reset(self) -> None:
        self.board.reset()
        self.future.clear()
        self.past.clear()
        self.moves = self.undos = 0
        self.revision += 1

    def snapshot(self, puzzle_id: str) -> dict[str, object]:
        """Explicit public allowlist. Never serialize the original generation result."""
        return {
            "id": puzzle_id,
            "size": self.board.size,
            "regions": self.board.regions.tolist(),
            "queens": self.board.queens.tolist(),
            "status": self.board.status.value,
            "revision": self.revision,
            "can_undo": bool(self.past),
            "can_redo": bool(self.future),
            "moves": self.moves,
            "undos": self.undos,
        }

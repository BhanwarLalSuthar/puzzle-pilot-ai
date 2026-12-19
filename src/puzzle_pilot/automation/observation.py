"""Validate a DOM snapshot and reconstruct it using the puzzle engine."""

import re
from dataclasses import dataclass

from puzzle_pilot.environment import GameStatus, PuzzleBoard


def _number(value: str | None) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"Expected a nonnegative decimal integer, got {value!r}")
    return int(value)


def _boolean(value: str | None) -> bool:
    if value not in ("true", "false"):
        raise ValueError(f"Expected a Boolean attribute, got {value!r}")
    return value == "true"


type Position = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Observation:
    size: int
    regions: tuple[tuple[int, ...], ...]
    queens: tuple[Position, ...]
    notes: tuple[Position, ...]
    status: GameStatus
    puzzle_id: str
    revision: int
    count: int
    queen_mode: bool
    completion_dialog: bool
    message: str
    alert: bool

    @classmethod
    def from_dom(cls, raw: dict) -> Observation:
        """Index cells by contractual coordinates and check visible progress."""
        size = _number(raw["size"])
        count, displayed_size = map(_number, raw["progress"].split(" of "))
        if size not in range(4, 9) or displayed_size != size or len(raw["cells"]) != size**2:
            raise ValueError("Inconsistent board dimensions or cell count")
        puzzle_id = raw["id"]
        if not isinstance(puzzle_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", puzzle_id):
            raise ValueError("Missing or malformed puzzle identity")
        regions: dict[Position, int] = {}
        queens, notes = [], []
        for test_id, r, c, label, queen, mark in raw["cells"]:
            row, col = position = (_number(r), _number(c))
            if row >= size or col >= size or position in regions:
                raise ValueError(f"Invalid or duplicate cell coordinate {position}")
            if test_id != f"cell-{row}-{col}":
                raise ValueError(f"Cell test ID disagrees with coordinate {position}")
            regions[position] = _number(label)
            if _boolean(queen):
                queens.append(position)
            if _boolean(mark):
                notes.append(position)
        if len(queens) != count or set(queens).intersection(notes):
            raise ValueError("Queen count or visible notes disagree with cells")
        return cls(
            size,
            tuple(tuple(regions[r, c] for c in range(size)) for r in range(size)),
            tuple(sorted(queens)),
            tuple(sorted(notes)),
            GameStatus(raw["status"]),
            puzzle_id,
            _number(raw["revision"]),
            count,
            _boolean(raw["queenMode"]),
            raw["completion"],
            raw["message"],
            raw["alert"],
        )

    def to_board(self) -> PuzzleBoard:
        """Validate layout, placements and status with an independent board."""
        board = PuzzleBoard(self.regions)
        if board.size != self.size:
            raise ValueError("Engine and rendered sizes disagree")
        for row, col in self.queens:
            board.place_queen(row, col)
        if board.status != self.status:
            raise ValueError("Engine and rendered board statuses disagree")
        return board

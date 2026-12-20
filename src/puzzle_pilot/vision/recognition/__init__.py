"""Recognize a single Play state from pixels, with explicit rejection."""

from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter

import cv2

from puzzle_pilot.environment import PuzzleBoard

from ..localization import Detection, Image, Settings, Status, detect
from .regions import Boundary, Matrix, RegionSettings, boundaries, partition
from .symbols import Evidence, Symbol, SymbolSettings, inspect_cell

type Flags = tuple[tuple[bool, ...], ...]


class Outcome(StrEnum):
    RECOGNIZED = "RECOGNIZED"
    BOARD_NOT_FOUND = "BOARD_NOT_FOUND"
    GRID_UNCERTAIN = "GRID_UNCERTAIN"
    REGION_UNCERTAIN = "REGION_UNCERTAIN"
    SYMBOL_UNCERTAIN = "SYMBOL_UNCERTAIN"
    INVALID_REGION_STRUCTURE = "INVALID_REGION_STRUCTURE"
    INVALID_QUEEN_STATE = "INVALID_QUEEN_STATE"
    OBSTRUCTED_BOARD = "OBSTRUCTED_BOARD"


@dataclass(frozen=True, slots=True)
class Config:
    detector: Settings = Settings()
    regions: RegionSettings = RegionSettings()
    symbols: SymbolSettings = SymbolSettings()


@dataclass(frozen=True, slots=True)
class Observation:
    status: Outcome
    geometry: Detection
    timings_ms: dict[str, float]
    reason: str = ""
    regions: Matrix | None = None
    queens: Flags | None = None
    notes: Flags | None = None
    symbols: tuple[Evidence, ...] = ()
    boundaries: tuple[Boundary, ...] = ()
    uncertain_cells: tuple[tuple[int, int], ...] = ()
    uncertain_boundaries: tuple[tuple[int, int], ...] = ()

    def to_board(self) -> PuzzleBoard:
        """Create an independent board. Marks never occupy or exclude a cell."""
        if self.status != Outcome.RECOGNIZED or self.queens is None:
            raise ValueError("Cannot use a rejected observation")
        board = PuzzleBoard(self.regions)
        _place(board, self.queens)
        return board


def _place(board: PuzzleBoard, queens: Flags) -> None:
    for r, row in enumerate(queens):
        for c, occupied in enumerate(row):
            if occupied:
                board.place_queen(r, c)


def recognize(pixels: Image, config: Config = Config()) -> Observation:
    """Public entry point. Geometry always comes from the pixel detector."""
    if not isinstance(config, Config):
        raise TypeError("Expected recognition settings")
    start = perf_counter()
    geometry = detect(pixels, config.detector)
    return _read(pixels, geometry, config, start)


def _read(pixels: Image, geometry: Detection, config: Config, start: float) -> Observation:
    """Downstream stages shared with the isolated geometry ablation."""
    located = perf_counter()
    timings = dict(geometry=(located - start) * 1000)
    details = {}

    def finish(status: Outcome, reason: str = "") -> Observation:
        timings["total"] = (perf_counter() - start) * 1000
        return Observation(status, geometry, timings, reason, **details)

    n = geometry.size
    if geometry.status != Status.DETECTED or n is None:
        outcome = {
            Status.BOARD_NOT_FOUND: Outcome.BOARD_NOT_FOUND,
            Status.INCOMPLETE_BOARD: Outcome.OBSTRUCTED_BOARD,
        }
        return finish(outcome.get(geometry.status, Outcome.GRID_UNCERTAIN), geometry.reason)

    image = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR) if pixels.ndim == 2 else pixels
    symbols = tuple(inspect_cell(image, c, config.symbols) for c in geometry.cells)
    marked = perf_counter()
    timings["symbols"] = (marked - located) * 1000
    edges = boundaries(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), geometry.cells, symbols, n, config.regions
    )
    timings["boundaries"] = (perf_counter() - marked) * 1000
    unknown = tuple((s.row, s.col) for s in symbols if s.symbol == Symbol.UNKNOWN)
    ambiguous = tuple((e.a, e.b) for e in edges if e.separate is None)
    details.update(
        symbols=symbols, boundaries=edges, uncertain_cells=unknown, uncertain_boundaries=ambiguous
    )
    try:
        regions = partition(n, edges)
    except ValueError as exc:
        return finish(Outcome.REGION_UNCERTAIN, str(exc))
    details["regions"] = regions
    try:
        board = PuzzleBoard(regions)
    except ValueError as exc:
        return finish(Outcome.INVALID_REGION_STRUCTURE, str(exc))
    if unknown:
        return finish(Outcome.SYMBOL_UNCERTAIN, "Unrecognized cell foreground or background")

    def flags(kind: Symbol) -> Flags:
        return tuple(
            tuple(s.symbol == kind for s in symbols[i : i + n]) for i in range(0, n * n, n)
        )

    queens = flags(Symbol.QUEEN)
    details.update(queens=queens, notes=flags(Symbol.NOTE))
    try:
        _place(board, queens)
    except ValueError as exc:
        return finish(Outcome.INVALID_QUEEN_STATE, str(exc))
    return finish(Outcome.RECOGNIZED)

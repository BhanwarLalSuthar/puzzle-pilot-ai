"""Load and cache empty boards from fixtures or eligible development layouts."""

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.environment.rules import is_integer

DEVELOPMENT_DATASET = Path("datasets/v1.0")
DEVELOPMENT_SPLITS = ("train", "validation")
SIZES = (4, 5, 6, 7, 8)

# The verified JSONL writer serializes sorted keys with compact separators.
_SPLIT = re.compile(r',"split":"([^"]+)","verified_unique":(?:true|false)\}\s*$')
_SIZE = re.compile(r',"board_size":([0-9]+),"fingerprint":')
_INDEX = re.compile(r',"puzzle_index":([0-9]+),"region_size_std":')
_REGIONS = re.compile(r',"regions":(\[\[[0-9,\[\]]+\]\]),"sampling":')


class PuzzleSource:
    """One board size with stable puzzle indices and isolated per-episode copies."""

    def __init__(
        self, size: int, layouts: Iterable[tuple[int, object]], *, split: str | None = None
    ) -> None:
        if split is not None and split not in DEVELOPMENT_SPLITS:
            raise ValueError("Invalid development split")
        self._split = split
        if not is_integer(size) or size not in SIZES:
            raise ValueError("Board size must be an integer from 4 through 8")
        self._size = int(size)
        self._boards: dict[int, PuzzleBoard] = {}
        for index, layout in layouts:
            if not is_integer(index) or index < 0 or index in self._boards:
                raise ValueError("Puzzle indices must be distinct nonnegative integers")
            board = PuzzleBoard(layout)
            if board.size != self.size:
                raise ValueError(f"Puzzle {index} does not match board size {self.size}")
            self._boards[int(index)] = board
        self._indices = tuple(sorted(self._boards))
        if not self._indices:
            raise ValueError(f"No eligible puzzles of size {self.size}")

    @property
    def split(self) -> str | None:
        """Preserve the selected partition, leaving local fixtures unpartitioned."""
        return self._split

    @property
    def size(self) -> int:
        """Return the source's fixed board size."""
        return self._size

    @property
    def puzzle_indices(self) -> tuple[int, ...]:
        """Return stable eligible indices for deterministic reset selection."""
        return self._indices

    def empty_board(self, puzzle_index: int) -> PuzzleBoard:
        """Return an independent empty board with the requested eligible layout."""
        if not is_integer(puzzle_index) or puzzle_index not in self._boards:
            raise ValueError(f"Puzzle index {puzzle_index!r} is not eligible for this source")
        return self._boards[puzzle_index].copy()

    @classmethod
    def from_fixtures(cls, size: int, layouts: Iterable[object]) -> PuzzleSource:
        """Number caller-provided fixtures by their input order."""
        return cls(size, enumerate(layouts))

    @classmethod
    def from_dataset(
        cls, size: int, split: str = "train", *, root: Path = DEVELOPMENT_DATASET
    ) -> PuzzleSource:
        """Load only the requested v1.0 development split and fixed size."""
        if split not in DEVELOPMENT_SPLITS:
            raise ValueError("Puzzle sources support only the train and validation splits")
        if not is_integer(size) or size not in SIZES:
            raise ValueError("Board size must be an integer from 4 through 8")
        return _development_sources(Path(root).resolve(), split)[int(size)]


@lru_cache(maxsize=4)
def _development_sources(root: Path, split: str) -> dict[int, PuzzleSource]:
    """Project the verified JSONL onto eligible IDs and geometry before decoding."""
    manifest_path = root / "manifest.json"
    inventory = root / "puzzles.jsonl"
    checksums = read_json(root / "checksums.json")
    if any(sha256_file(path) != checksums.get(path.name) for path in (manifest_path, inventory)):
        raise ValueError("Development puzzle inventory or manifest checksum differs")
    manifest = read_json(manifest_path)
    if manifest["dataset_version"] != "v1.0" or manifest["status"] != "complete":
        raise ValueError("Puzzle sources require a complete v1.0 dataset")

    by_size = defaultdict(list)
    with inventory.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            partition = _SPLIT.search(line)
            if partition is None:
                raise ValueError(f"Invalid canonical JSONL partition at line {number}")
            if partition[1] != split:
                continue
            size, index, regions = _SIZE.search(line), _INDEX.search(line), _REGIONS.search(line)
            if size is None or index is None or regions is None:
                raise ValueError(f"Invalid canonical JSONL layout at line {number}")
            by_size[int(size[1])].append((int(index[1]), json.loads(regions[1])))

    counts = manifest["counts_by_size_and_split"]
    if any(len(by_size[n]) != counts[str(n)][split]["puzzles"] for n in SIZES):
        raise ValueError(f"Development puzzle inventory differs from manifest for {split}")
    return {n: PuzzleSource(n, by_size[n], split=split) for n in SIZES}

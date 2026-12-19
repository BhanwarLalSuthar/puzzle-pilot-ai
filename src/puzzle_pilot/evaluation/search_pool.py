"""Build an isolated search benchmark using the established generation mixture."""

import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.generation import PuzzleGenerator
from puzzle_pilot.generation.benchmark import STRATEGIES
from puzzle_pilot.generation.canonical import puzzle_fingerprint
from puzzle_pilot.rl.puzzle_source import PuzzleSource
from puzzle_pilot.solvers import BacktrackingSolver
from puzzle_pilot.training.run_files import write_json

from .independent_pool import quotas
from .search_benchmark import COUNTS

VERSION = "v1.2_search"
ROOT = Path("datasets") / VERSION
INVENTORIES = {
    "datasets/v0.1/puzzles.jsonl": r',"fingerprint":"([a-f0-9]{64})",',
    "datasets/v1.0/puzzles.jsonl": r',"fingerprint":"([a-f0-9]{64})",',
    "datasets/v1.1_rl_benchmark/layouts.json": r'^  "([a-f0-9]{64})": \[',
}
ESTABLISHED = Path("configs/datasets/v1.1_rl_benchmark.json")


def development_boards():
    boards = {}
    for size, expected in COUNTS.items():
        source = PuzzleSource.from_dataset(size, "validation")
        if len(source.puzzle_indices) != expected:
            raise ValueError("Wrong validation quota")
        for index in source.puzzle_indices:
            board = source.empty_board(index)
            key = puzzle_fingerprint(board.regions)
            if key in boards:
                raise ValueError("Duplicate validation puzzle")
            boards[key] = board
    return boards


def prior_identities() -> set[str]:
    """Use inventory fingerprints without decoding historical solutions or layouts."""
    seen = set()
    for filename, pattern in INVENTORIES.items():
        path = Path(filename)
        if path.name == "puzzles.jsonl":
            checksum = read_json(path.parent / "checksums.json")[path.name]
            expected = {"v0.1": 500, "v1.0": 5000}[path.parent.name]
        else:
            checksum = read_json(path.parent / "manifest.json")["files"][path.name]
            expected = 500
        if sha256_file(path) != checksum:
            raise ValueError(f"Inventory checksum differs for {path}")
        with path.open(encoding="utf8") as stream:
            ids = {match[1] for line in stream if (match := re.search(pattern, line))}
        if len(ids) != expected or seen.intersection(ids):
            raise ValueError(f"Incomplete or overlapping inventory for {path}: {len(ids)}")
        seen.update(ids)
    return seen


def generation_plan(seed: int) -> list[dict]:
    config = read_json(ESTABLISHED)
    mixture = config["mixture_percent_by_size"]
    return [
        dict(
            size=size,
            mode=mode,
            count=count,
            seed=derive_seed(seed, VERSION, size, mode),
            arguments=STRATEGIES[mode],
            max_attempts=config["max_attempts_per_size_and_mode"],
            max_seconds=config["max_seconds_per_size_and_mode"],
        )
        for size, total in COUNTS.items()
        for mode, count in quotas(total, mixture[str(size)]).items()
    ]


def verify_pool(layouts: dict, excluded: set, counts: dict | None = None) -> dict:
    """Verify structural validity, canonical identity, and uniqueness with cutoff two."""
    boards = {}
    solver = BacktrackingSolver()
    for key, regions in layouts.items():
        board = PuzzleBoard(regions)
        if key in excluded or key != puzzle_fingerprint(board.regions):
            raise ValueError("Canonical isolation or identity failure")
        if solver.count_solutions(board, limit=2) != 1:
            raise ValueError(f"Puzzle {key} is not uniquely solvable")
        boards[key] = board
    if counts is not None and Counter(b.size for b in boards.values()) != counts:
        raise ValueError("Independent puzzle quota differs")
    return boards


def build_pool(plan, excluded, candidate_sha, root=ROOT):
    """Resume a deterministic build at generation-group boundaries and reproduce each group."""
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    layout_path = root / "layouts.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["candidate_sha256"] != candidate_sha or manifest[
            "layouts_sha256"
        ] != sha256_file(layout_path):
            raise ValueError("Independent benchmark identity differs")
        return verify_pool(read_json(layout_path), excluded, COUNTS)

    seen = set(excluded)
    layouts = {}
    audits = []
    for index, group in enumerate(plan):
        path = root / f"group_{index:02d}.json"
        if path.exists():
            record = read_json(path)
            if record["candidate_sha256"] != candidate_sha or record["plan"] != group:
                raise ValueError("Generation checkpoint differs from the frozen candidate")
        else:

            def generate(group=group):
                batch = PuzzleGenerator(group["seed"], **group["arguments"]).generate_batch(
                    group["count"],
                    size=group["size"],
                    exclude_fingerprints=seen,
                    max_attempts=group["max_attempts"],
                    max_seconds=group["max_seconds"],
                    require_unique=True,
                )
                boards = {p.metrics.fingerprint: p.board.regions.tolist() for p in batch.puzzles}
                return batch, boards

            batch, boards = generate()
            if len(boards) != group["count"]:
                raise RuntimeError(f"Independent generation quota failed for {group}")
            repeated, reproduced = generate()
            if boards != reproduced or batch.stats.attempts != repeated.stats.attempts:
                raise RuntimeError("Independent generation did not reproduce")
            record = dict(
                plan=group,
                candidate_sha256=candidate_sha,
                boards=boards,
                stats=asdict(batch.stats),
                reproduced=True,
            )
            write_json(path, record)
            print(
                f"v1.2 generated {group['size']}x{group['size']} {group['mode']}: {len(boards)}",
                flush=True,
            )
        group_boards = record["boards"]
        verify_pool(group_boards, seen, {group["size"]: group["count"]})
        seen.update(group_boards)
        layouts.update(group_boards)
        audits.append(
            {k: v for k, v in record.items() if k != "boards"} | {"sha256": sha256_file(path)}
        )
    verified = verify_pool(layouts, excluded, COUNTS)
    write_json(layout_path, layouts)
    write_json(
        manifest_path,
        dict(
            version=VERSION,
            candidate_sha256=candidate_sha,
            excluded=len(excluded),
            layouts_sha256=sha256_file(layout_path),
            groups=audits,
            verified_unique=len(verified),
        ),
    )
    return verified

"""Validation-only observations and batch-one CPU references for Phase 10C."""

import json
from collections.abc import Iterator
from time import perf_counter

import numpy as np
import torch

from export_browser_models import EXPORTS, OUT, ROOT, SIZES, identity, sha256_file
from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.evaluation.inference_artifact import greedy_inference
from puzzle_pilot.generation.canonical import puzzle_fingerprint
from puzzle_pilot.models import greedy_action, masked_probabilities
from puzzle_pilot.solvers import BacktrackingSolver
from puzzle_pilot.training.run_files import write_json

WARMUPS = 10
REPEATS = 100
DATA = ROOT / "datasets/v1.0"


def regions_from_edges(features: np.ndarray) -> np.ndarray:
    """Read geometry only from validation shards, avoiding the mixed-split inventory."""
    size = features.shape[-1]
    regions = np.full((size, size), -1)
    label = 0
    for start in np.ndindex(regions.shape):
        if regions[start] >= 0:
            continue
        stack = [start]
        while stack:
            r, c = stack.pop()
            if regions[r, c] >= 0:
                continue
            regions[r, c] = label
            for i, neighbor in enumerate(((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)), 6):
                if not features[i, r, c]:
                    stack.append(neighbor)
        label += 1
    np.testing.assert_array_equal(encode_state(PuzzleBoard(regions))[6:], features[6:])
    return regions


def positions(size: int) -> Iterator[dict]:
    path = f"validation/size_{size}.npz"
    digest = sha256_file(DATA / path)
    if digest != json.loads((DATA / "checksums.json").read_text())[path]:
        raise ValueError("Validation shard changed")
    with np.load(DATA / path) as data:
        indices, features = data["puzzle_indices"], data["features"]
    seen = set()
    for index in np.unique(indices):
        layout = regions_from_edges(features[np.flatnonzero(indices == index)[0]])
        fingerprint = puzzle_fingerprint(layout)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        base = dict(
            size=size,
            index=int(index),
            puzzle=fingerprint,
            regions=layout.tolist(),
            shard_sha256=digest,
            ordinal=len(seen),
        )
        board = PuzzleBoard(layout)
        path_ids = [a.action_id for a in BacktrackingSolver().solve(board).actions]
        if len(path_ids) != size:
            raise ValueError("Unsolvable validation layout")
        for kind, count in [
            ("empty", 0),
            ("partial", 1),
            ("middle", size // 2),
            ("single", size - 1),
            ("solved", size),
        ]:
            yield dict(base, kind=kind, queens=path_ids[:count])
        yield dict(
            base, kind="relabeled", queens=path_ids[:1], regions=(101 - 11 * layout).tolist()
        )
        # Start outside the unique solution. A maximal legal prefix must be a dead end.
        moves = [next(i for i in range(size**2) if i not in path_ids)]
        board.place_queen(*divmod(moves[0], size))
        while board.get_action_mask().any():
            moves.append(int(np.flatnonzero(board.get_action_mask())[0]))
            board.place_queen(*divmod(moves[-1], size))
        if not board.is_dead_end():
            raise ValueError("Expected observable dead end")
        yield dict(base, kind="dead", queens=moves)
        if len(seen) == 20:
            break
    if len(seen) != 20:
        raise ValueError("Insufficient distinct validation layouts")
    stripes = [[10 * r + 3] * size for r in range(size)]
    for kind, queens in [
        ("distant", [0, 2 * size + 2]),
        ("corners", [size - 1, size * (size - 1)]),
    ]:
        yield dict(
            size=size, regions=stripes, queens=queens, kind=kind, puzzle="crafted", ordinal=0
        )


def restore(row: dict) -> PuzzleBoard:
    board = PuzzleBoard(row["regions"])
    for action in row["queens"]:
        board.place_queen(*divmod(action, board.size))
    return board


def reference(logits: torch.Tensor, mask: torch.Tensor) -> dict:
    scores = logits[0].tolist()
    probs = masked_probabilities(logits, mask)[0]
    ids = torch.nonzero(mask[0]).flatten().tolist()
    ids.sort(key=lambda i: (-scores[i], i))
    return dict(
        logits=scores,
        probabilities=probs.tolist(),
        greedy=int(greedy_action(logits, mask)[0]),
        top=ids[:3],
        entropy=float(-torch.special.xlogy(probs, probs).sum()),
    )


@torch.inference_mode()
def benchmark_cpu(model: torch.nn.Module, board: PuzzleBoard) -> dict:
    def decision():
        start = perf_counter()
        features = torch.from_numpy(encode_state(board)[None])
        mask = features[:, 1].flatten(1).bool()
        before = perf_counter()
        logits = model(features)
        after = perf_counter()
        reference(logits, mask)
        end = perf_counter()
        return dict(
            forward=(after - before) * 1000,
            encode=(before - start) * 1000,
            decision=(end - start) * 1000,
            postprocess=(end - after) * 1000,
        )

    first = decision()
    for _ in range(WARMUPS):
        decision()
    samples = [decision() for _ in range(REPEATS)]
    stages = []
    for _ in range(REPEATS):
        start = perf_counter()
        board.get_action_mask()
        stages.append(dict(mask=(perf_counter() - start) * 1000))
    return dict(first=first, samples=samples, stages=stages)


@torch.inference_mode()
def generate() -> None:
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    models = {name: identity(name)[0] for name in EXPORTS}
    timings = {}
    traces = {}
    rows = []
    for size in SIZES:
        for row in positions(size):
            board = restore(row)
            if row["kind"] == "empty" and row["ordinal"] <= 2:
                for name, model in models.items():
                    if row["ordinal"] == 1:
                        timings[f"{name}/{size}"] = benchmark_cpu(model, board)
                    result = greedy_inference(model, board)
                    traces[f"{name}/{size}/{row['ordinal']}"] = {
                        k: result[k] for k in ("status", "moves")
                    }
            features = torch.from_numpy(encode_state(board)[None])
            mask = torch.from_numpy(board.get_action_mask()[None])
            outputs = {name: reference(model(features), mask) for name, model in models.items()}
            rows.append(
                dict(
                    row,
                    status=board.status.value,
                    features=features.flatten().int().tolist(),
                    mask=mask.flatten().int().tolist(),
                    outputs=outputs,
                )
            )
    payload = json.dumps(rows, allow_nan=False, separators=(",", ":")).encode()
    path = OUT / "fixtures.json"
    if path.exists() and path.read_bytes() != payload:
        raise ValueError("Existing PyTorch reference differs. Preserve it before regenerating.")
    if not path.exists():
        path.write_bytes(payload)
    write_json(
        OUT / "cpu.json", dict(fixtures_sha256=sha256_file(path), timings=timings, traces=traces)
    )
    print(len(rows), "states", sha256_file(path))


if __name__ == "__main__":
    generate()

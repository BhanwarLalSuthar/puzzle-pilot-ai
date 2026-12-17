"""Compare development distributions and derive reusable validation subsets."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from puzzle_pilot.evaluation.baselines import Observation, forced_actions, singleton_cells

from .encoding import FeatureChannel
from .phase6_integrity import provenance_path
from .storage import load_shard, read_json, read_puzzles, shard_path

DEVELOPMENT = ("train", "validation")


def challenge_flags(
    *,
    size: int,
    depth: int,
    singleton_count: int,
    singleton_available: bool,
    forced_available: bool,
    legal_count: int,
    correct_count: int,
    nodes: int,
    threshold: int,
) -> dict[str, bool]:
    """Apply fixed observable or expert-search descriptors to a validation state."""
    return {
        "zero_singleton_board": singleton_count == 0,
        "at_most_one_singleton_board": singleton_count <= 1,
        "no_singleton_move": not singleton_available,
        "no_forced_move": not forced_available,
        "mixed_choice": 0 < correct_count < legal_count,
        "intermediate_depth": 2 <= depth <= size - 2,
        "size_7_or_8": size in (7, 8),
        "high_search_cost": nodes >= threshold,
    }


def _hist(values) -> dict:
    return dict(sorted(Counter(values).items()))


def _development_puzzles(root: Path) -> dict:
    return {
        p["puzzle_index"]: p
        for p in read_puzzles(root / "puzzles.jsonl")
        if p["split"] in DEVELOPMENT
    }


def _puzzle_summary(puzzles: list[dict], fallback: str) -> dict:
    def proportion(hits: int):
        return hits / len(puzzles) if puzzles else None

    return {
        "puzzles": len(puzzles),
        "by_size": _hist(p["board_size"] for p in puzzles),
        "by_split": _hist(p["split"] for p in puzzles),
        "modes": _hist(p["generation_config"].get("strategy", fallback) for p in puzzles),
        "region_sizes": _hist(n for p in puzzles for n in p["region_sizes"]),
        "singleton_counts": _hist(p["singleton_regions"] for p in puzzles),
        "zero_singleton_fraction": proportion(sum(p["singleton_regions"] == 0 for p in puzzles)),
        "at_most_one_singleton_fraction": proportion(
            sum(p["singleton_regions"] <= 1 for p in puzzles)
        ),
        "over_half_singleton_fraction": proportion(
            sum(p["singleton_regions"] > p["board_size"] / 2 for p in puzzles)
        ),
        "mean_singletons": sum(p["singleton_regions"] for p in puzzles) / len(puzzles)
        if puzzles
        else None,
        "solver_nodes": _hist(p["solver_statistics"]["nodes_visited"] for p in puzzles),
        "solver_backtracks": _hist(p["solver_statistics"]["backtracks"] for p in puzzles),
    }


def _state_rows(root: Path, puzzles: dict, split: str):
    if split not in DEVELOPMENT:
        raise ValueError("Quality analysis uses only the development splits")
    manifest = read_json(root / "manifest.json")
    for key, partition in sorted(manifest["counts_by_size_and_split"].items()):
        size = int(key)
        arrays = load_shard(root / shard_path(split, size), size, partition[split]["samples"])
        regions = {
            index: np.asarray(p["regions"], dtype=np.intp)
            for index, p in puzzles.items()
            if p["split"] == split and p["board_size"] == size
        }
        singleton = {index: singleton_cells(layout) for index, layout in regions.items()}
        for index, state, depth, legal, correct in zip(
            arrays["puzzle_indices"],
            arrays["state_ids"],
            arrays["placed_queen_counts"],
            arrays["legal_action_masks"],
            arrays["correct_action_masks"],
            strict=True,
        ):
            puzzle = puzzles[int(index)]
            yield (
                puzzle,
                bytes(state).decode("ascii"),
                {
                    "size": size,
                    "depth": int(depth),
                    "singleton_count": puzzle["singleton_regions"],
                    "singleton_available": bool(np.any(legal & singleton[index])),
                    "forced_available": bool(
                        forced_actions(Observation(regions[index], legal)).size
                    ),
                    "legal_count": int(legal.sum()),
                    "correct_count": int(correct.sum()),
                    "nodes": puzzle["solver_statistics"]["nodes_visited"],
                },
            )


def _threshold(puzzles: dict) -> int:
    nodes = [
        p["solver_statistics"]["nodes_visited"] for p in puzzles.values() if p["split"] == "train"
    ]
    if not nodes:
        raise ValueError("The challenge threshold requires training puzzles")
    return int(np.percentile(nodes, 90, method="higher"))


def validation_subsets(root: Path) -> dict[str, list[str]]:
    """Return deterministic state ID lists defined by training and validation metadata."""
    puzzles = _development_puzzles(root)
    threshold = _threshold(puzzles)
    result = {
        key: []
        for key in challenge_flags(
            size=4,
            depth=0,
            singleton_count=0,
            singleton_available=False,
            forced_available=False,
            legal_count=16,
            correct_count=4,
            nodes=0,
            threshold=threshold,
        )
    }
    for _, state, observation in _state_rows(root, puzzles, "validation"):
        for key, hit in challenge_flags(**observation, threshold=threshold).items():
            if hit:
                result[key].append(state)
    return result


def _state_summary(rows: list[dict]) -> dict:
    count = len(rows)
    no_forced = sum(not row["forced_available"] for row in rows)
    return {
        "states": count,
        "legal_counts": _hist(row["legal_count"] for row in rows),
        "correct_counts": _hist(row["correct_count"] for row in rows),
        "depths": _hist(row["depth"] for row in rows),
        "remaining": _hist(row["size"] - row["depth"] for row in rows),
        "forced_prevalence": (count - no_forced) / count if count else None,
        "no_forced_states": no_forced,
        "no_singleton_states": sum(not row["singleton_available"] for row in rows),
    }


def analyze_development(root: Path) -> dict:
    """Read only development shards, collecting exact challenge counts for validation."""
    puzzles = _development_puzzles(root)
    threshold = _threshold(puzzles)
    fallback = "legacy"
    combined = []
    splits = {}
    challenge_count: Counter[str] = Counter()
    challenge_puzzles: dict[str, set[str]] = defaultdict(set)
    for split in DEVELOPMENT:
        observations = []
        for puzzle, _, observation in _state_rows(root, puzzles, split):
            observations.append(observation)
            if split == "validation":
                for key, hit in challenge_flags(**observation, threshold=threshold).items():
                    challenge_count[key] += hit
                    if hit:
                        challenge_puzzles[key].add(puzzle["fingerprint"])
        combined.extend(observations)
        splits[split] = _puzzle_summary(
            [p for p in puzzles.values() if p["split"] == split], fallback
        ) | _state_summary(observations)
    return {
        "overall": _puzzle_summary(list(puzzles.values()), fallback) | _state_summary(combined),
        "by_split": splits,
        "by_size": {
            size: _puzzle_summary(
                [p for p in puzzles.values() if p["board_size"] == size], fallback
            )
            | _state_summary([row for row in combined if row["size"] == size])
            for size in sorted({p["board_size"] for p in puzzles.values()})
        },
        "challenge": {
            key: {"states": count, "puzzles": len(challenge_puzzles[key])}
            for key, count in challenge_count.items()
        },
        "search_threshold": {
            "training_percentile": 90,
            "method": "higher",
            "minimum_nodes_inclusive": threshold,
        },
    }


def training_collection(root: Path) -> tuple[dict, list[dict]]:
    """Read only training sidecars and produce intervention statistics and replay inputs."""
    puzzles = {
        p["puzzle_index"]: {
            "index": p["puzzle_index"],
            "fingerprint": p["fingerprint"],
            "size": p["board_size"],
            "regions": p["regions"],
            "singletons": p["singleton_regions"],
            "mode": p["generation_config"]["strategy"],
            "steps": [],
        }
        for p in _development_puzzles(root).values()
        if p["split"] == "train"
    }
    manifest = read_json(root / "manifest.json")
    totals = Counter()
    by_size: dict[int, Counter] = defaultdict(Counter)
    by_depth: dict[int, Counter] = defaultdict(Counter)
    for key in manifest["counts_by_size_and_split"]:
        size = int(key)
        arrays = load_shard(
            root / shard_path("train", size),
            size,
            manifest["counts_by_size_and_split"][key]["train"]["samples"],
        )
        metadata = read_puzzles(root / provenance_path(size))
        for row, entry in enumerate(metadata):
            puzzle = puzzles[entry["puzzle_index"]]
            totals["distinct_final"] += 1
            totals["stratified"] += "stratified" in entry["sources"]
            totals["overlap"] += len(entry["sources"]) == 2
            policy = entry["policy"]
            if policy is None:
                continue
            intervention = policy["intervention"]
            totals["policy"] += 1
            totals["interventions"] += intervention
            totals["interventions_with_singleton"] += intervention and entry["singleton_available"]
            totals["interventions_with_forced"] += intervention and entry["forced_available"]
            for group in (by_size[size], by_depth[entry["depth"]]):
                group["steps"] += 1
                group["interventions"] += intervention
            puzzle["steps"].append(
                {
                    "placed": np.flatnonzero(
                        arrays["features"][row, FeatureChannel.QUEENS]
                    ).tolist(),
                    "depth": entry["depth"],
                    "sources": entry["sources"],
                    **policy,
                }
            )
    replays = list(puzzles.values())
    for puzzle in replays:
        puzzle["steps"].sort(key=lambda state: state["depth"])
        puzzle["interventions"] = sum(step["intervention"] for step in puzzle["steps"])
    total = totals["interventions"]
    return dict(totals) | {
        "intervention_rate": total / totals["policy"] if totals["policy"] else None,
        "puzzles_with_intervention": sum(puzzle["interventions"] > 0 for puzzle in replays),
        "fraction_with_singleton": totals["interventions_with_singleton"] / total
        if total
        else None,
        "fraction_with_forced": totals["interventions_with_forced"] / total if total else None,
        "by_size": {
            size: dict(g) | {"rate": g["interventions"] / g["steps"]}
            for size, g in sorted(by_size.items())
        },
        "by_depth": {
            depth: dict(g) | {"rate": g["interventions"] / g["steps"]}
            for depth, g in sorted(by_depth.items())
        },
    }, replays

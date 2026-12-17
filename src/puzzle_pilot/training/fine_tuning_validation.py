"""Fixed validation observations, challenge slices, and paired greedy outcomes."""

from collections import Counter
from math import exp
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch import nn

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.loaders import LoaderConfig, make_loader
from puzzle_pilot.data.phase6_integrity import provenance_path
from puzzle_pilot.data.phase6_quality import validation_subsets
from puzzle_pilot.data.storage import read_json, read_puzzles, shard_path
from puzzle_pilot.evaluation.metrics import puzzle_info

from .trainer import Validation

PUZZLE_GROUPS = (
    "zero_singleton_board",
    "at_most_one_singleton_board",
    "size_7_or_8",
    "high_search_cost",
)


def checked_split(root: Path, split: str, fingerprint: str, *, training_sidecars: bool = False):
    """Verify the pinned manifest and requested development shards before loading rows."""
    if split not in ("train", "validation") or training_sidecars and split != "train":
        raise ValueError("Fine-tuning only loads development splits")
    manifest = read_json(root / "manifest.json")
    if manifest["semantic_fingerprint"] != fingerprint or manifest["status"] != "complete":
        raise ValueError("Fine-tuning dataset fingerprint or status differs")
    checksums = read_json(root / "checksums.json")
    sizes = sorted(map(int, manifest["counts_by_size_and_split"]))
    files = ["manifest.json", "puzzles.jsonl", *(shard_path(split, s) for s in sizes)]
    if training_sidecars:
        files.extend(provenance_path(s) for s in sizes)
    for name in files:
        if sha256_file(root / name) != checksums[name]:
            raise ValueError(f"Development shard checksum mismatch: {name}")
    return make_loader(root, split, LoaderConfig(batch_size=32), verification="none")


def rollout_summary(paths: list[dict]) -> dict:
    """Summarize terminal outcomes and the first non-solution placement depth."""
    count = len(paths)
    solved = sum(t["status"] == "SOLVED" for t in paths)
    return {
        "puzzles": count,
        "solved": solved,
        "solve_rate": solved / count if count else None,
        "dead_end_rate": mean(t["status"] == "DEAD_END" for t in paths) if count else None,
        "invalid_action_rate": mean(t["invalid"] for t in paths) if count else None,
        "mean_moves": mean(len(t["actions"]) for t in paths) if count else None,
        "first_error_depths": dict(
            sorted(
                Counter(
                    str(t["first_error_depth"]) for t in paths if t["first_error_depth"] is not None
                ).items(),
                key=lambda kv: int(kv[0]),
            )
        ),
    }


class FineValidation:
    """Report state-level and puzzle-level results using the existing evaluation engine."""

    def __init__(
        self, root: Path, fingerprint: str, *, challenge: bool = True, research: bool = False
    ) -> None:
        loader = checked_split(root, "validation", fingerprint)
        self.engine = Validation(loader, puzzle_info(root, "validation"))
        self.research = research
        self.reference = {
            p["puzzle_index"]: set(p["audit"]["solution_action_ids"])
            for p in read_puzzles(root / "puzzles.jsonl")
            if p["split"] == "validation"
        }
        if set(self.reference) != self.engine.puzzles.keys():
            raise ValueError("Validation solution references lack exact split coverage")
        self.puzzle_groups: dict[str, set[int]] = {}
        if challenge:
            cases = {name: set(ids) for name, ids in validation_subsets(root).items()}
            self.puzzle_groups = {name: set() for name in PUZZLE_GROUPS}
            for batch, slices in self.engine.batches:
                for name, ids in cases.items():
                    if name == "mixed_choice":
                        continue  # The existing policy metrics compute this slice.
                    mask = torch.tensor([state in ids for state in batch["state_id"]])
                    slices[name] = mask
                    if name in self.puzzle_groups:
                        self.puzzle_groups[name].update(batch["puzzle_index"][mask].tolist())
        self.sizes = sorted({puzzle.size for puzzle in self.engine.puzzles.values()})

    def evaluate(
        self, model: nn.Module, device: str, *, rank_errors: bool = False
    ) -> tuple[dict, dict]:
        """Keep reference solutions out of rollout selection, then label errors offline."""
        started = perf_counter()
        metrics, accuracy = self.engine.evaluate_with_puzzles(model, device, research=self.research)
        state_seconds = perf_counter() - started
        started = perf_counter()
        paths = self.engine.rollout_paths(model, device, batch_size=64, record_logits=rank_errors)
        for index, path in paths.items():
            path["first_error_depth"] = next(
                (
                    depth
                    for depth, action in enumerate(path["actions"])
                    if action not in self.reference[index]
                ),
                None,
            )
            if rank_errors:
                decisions = path.pop("decision_logits")
                depth = path["first_error_depth"]
                if depth is not None:
                    path["first_error_ranking"] = first_error_ranking(
                        decisions[depth], self.reference[index], path["actions"][depth]
                    )
        result = {
            "states": metrics,
            "rollout": rollout_summary(list(paths.values())),
            "rollout_by_size": {
                str(size): rollout_summary(
                    [paths[i] for i, puzzle in self.engine.puzzles.items() if puzzle.size == size]
                )
                for size in self.sizes
            },
            "rollout_challenges": {
                name: rollout_summary([path for i, path in paths.items() if i in ids])
                for name, ids in self.puzzle_groups.items()
            },
            "validation_seconds": state_seconds,
            "rollout_seconds": perf_counter() - started,
        }
        details = {
            puzzle.fingerprint: paths[index]
            | {"size": puzzle.size, "action_rows_hits": accuracy[index]}
            for index, puzzle in self.engine.puzzles.items()
        }
        return result, details


def first_error_ranking(
    legal_logits: list[tuple[int, float]], correct: set[int], action: int
) -> dict:
    """Rank remaining correct alternatives offline after the autonomous selection."""
    ranked = sorted(legal_logits, key=lambda item: (-item[1], item[0]))
    if ranked[0][0] != action or action in correct:
        raise ValueError("Expected a recorded greedy first error")
    best = [
        (index + 1, cell, logit) for index, (cell, logit) in enumerate(ranked) if cell in correct
    ]
    if not best:
        raise ValueError("A first-error state must retain at least one correct legal move")
    shift = ranked[0][1]
    normalizer = sum(exp(logit - shift) for _, logit in ranked)
    return {
        "selected": action,
        "selected_probability": 1 / normalizer,
        "correct_alternatives": [
            {"rank": rank, "action": cell, "probability": exp(logit - shift) / normalizer}
            for rank, cell, logit in best
        ],
        "best_correct_rank": best[0][0],
        "best_correct_logit_gap": shift - best[0][2],
    }

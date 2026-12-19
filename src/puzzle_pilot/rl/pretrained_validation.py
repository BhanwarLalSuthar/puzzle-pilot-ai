"""Offline development scoring. Only immutable checkpoints and validation labels meet here."""

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.loaders import LoaderConfig, make_loader
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT, load_artifact
from puzzle_pilot.training.metrics import decision_slices, merge_metrics, policy_metrics
from puzzle_pilot.training.run_files import write_json

from .ppo_losses import exact_kl
from .preservation_diagnostics import completed, quality
from .pretrained_study import EVALUATIONS, initialize
from .puzzle_source import DEVELOPMENT_DATASET, SIZES, PuzzleSource
from .scratch_study import episode_summary, evaluate_size, validation_groups

LEGACY = Path("datasets/v0.1")


def integrity() -> dict:
    """Verify shared inventory and development payloads without opening held-out shards."""
    checked = {}
    for root in (LEGACY, DEVELOPMENT_DATASET):
        for name, digest in read_json(root / "checksums.json").items():
            if name.startswith(("validation/", "train/")) or name in (
                "manifest.json",
                "puzzles.jsonl",
            ):
                if sha256_file(root / name) != digest:
                    raise ValueError(f"Integrity failure {root / name}")
                checked[str(root / name)] = digest
    return checked


def legacy_sources() -> dict:
    layouts = defaultdict(list)
    with (LEGACY / "puzzles.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            if '"split":"validation"' in line:
                row = json.loads(line)
                layouts[row["board_size"]].append((row["puzzle_index"], row["regions"]))
    return {n: PuzzleSource(n, layouts[n], split="validation") for n in SIZES}


def batches(sources: dict):
    """Cache CPU features and fixed reference logits once across checkpoints."""
    ref = load_artifact(ARTIFACT, "cpu").eval()
    threshold, meta = validation_groups()
    regions = {i: s.empty_board(i).regions for s in sources.values() for i in s.puzzle_indices}
    for batch in make_loader(
        DEVELOPMENT_DATASET, "validation", LoaderConfig(batch_size=128), verification="none"
    ):
        ids = batch["puzzle_index"].tolist()
        sizes = batch["board_size"]
        counts = torch.tensor([meta[i]["singleton_regions"] for i in ids])
        groups = decision_slices(batch, regions) | {f"size_{n}": sizes == n for n in SIZES}
        groups.update(
            zero_singleton_board=counts == 0,
            at_most_one_singleton_board=counts <= 1,
            size_7_or_8=sizes >= 7,
            high_search_cost=torch.tensor([meta[i]["nodes_visited"] >= threshold for i in ids]),
        )
        yield batch, groups, ref(batch["features"])


@torch.no_grad()
def action_scores(model, cache: list) -> dict:
    metrics = defaultdict(list)
    drift = []
    agreement = []
    for batch, groups, reference in cache:
        logits = model.actor(batch["features"])
        legal = batch["legal_action_mask"]
        scores = policy_metrics(
            logits, legal, batch["correct_action_mask"], batch["target_distribution"], slices=groups
        )
        for group, value in scores.items():
            metrics[group].append(value)
        drift.append(exact_kl(reference, logits, legal))
        agreement.append(
            reference.masked_fill(~legal, -torch.inf).argmax(1)
            == logits.masked_fill(~legal, -torch.inf).argmax(1)
        )
    result = {k: asdict(merge_metrics(v)) for k, v in metrics.items()}
    if result["all"]["samples"] != 6000:
        raise ValueError("Incomplete development state coverage")
    return dict(
        groups=result,
        reference_to_current=torch.cat(drift).mean().item(),
        agreement=torch.cat(agreement).double().mean().item(),
    )


def critic(rows: list, constant: float) -> dict:
    """Compare with one frozen training mean on the same diagnostic states."""
    result = quality(rows)
    for group in [result, *result["depth"].values()]:
        group["train_constant"] = constant
        group["train_mse"] = group["constant_mse"] + (constant - group["constant"]) ** 2
    return result


def completion(rows: list) -> dict:
    return episode_summary(rows) | dict(
        dead_end_rate=sum(r["end_reason"] == "dead_end" for r in rows) / len(rows)
    )


def puzzle_scores(data: dict, metadata: dict) -> dict:
    results = {}
    for mode, item in data.items():
        by_size = {
            n: [r for trial in trials.values() for r in trial["outcomes"]]
            for n, trials in item["samples"].items()
        }
        rows = sum(by_size.values(), [])
        results[mode] = dict(
            summary=completion(rows) | dict(macro_rate=item["summary"]["macro_rate"]),
            sizes={n: completion(group) for n, group in by_size.items()},
            larger=completion(by_size["7"] + by_size["8"]),
            at_most_one=completion(
                [r for r in rows if metadata[r["puzzle_index"]]["singleton_regions"] <= 1]
            ),
            zero_singleton=item["zero_singleton"],
            high_search_cost=item["high_search_cost"],
        )
    return results


def relative(model, initial) -> dict:
    def vector(params):
        return torch.cat([p.detach().flatten().double() for p in params])

    result = {}
    for name, group in model.parameter_groups().items():
        before = vector(initial.parameter_groups()[name])
        result[name] = float((vector(group) - before).norm() / before.norm())
    return result


@torch.no_grad()
def score(path: Path, cache: list, sources: dict, legacy: dict) -> dict:
    history = read_json(path / "history.json")
    initial = initialize(42).eval()
    model = initialize(42).eval()
    _, metadata = validation_groups()
    scores = {}
    for cycle in EVALUATIONS:
        file = path / f"cycle-{cycle:02}.pt"
        if not file.exists():
            break
        data = read_json(path / f"validation-{cycle:02}.json")
        if cycle:
            state = torch.load(file, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            if (
                model_fingerprint(model) != history[cycle - 1]["policy_version"]
                or state["rollouts"] != cycle
            ):
                raise ValueError("Checkpoint identity mismatch")
        key = str(cycle)
        record = puzzle_scores(data, metadata)
        record.update(actions=action_scores(model, cache), relative=relative(model, initial))
        if not cycle and record["actions"]["reference_to_current"] != 0:
            raise ValueError("Initial validation logits differ")
        if cycle in (0, 60):
            old = {str(n): evaluate_size(model, s, None)["outcomes"] for n, s in legacy.items()}
            record["legacy"] = dict(
                summary=completion(sum(old.values(), [])),
                sizes={n: completion(v) for n, v in old.items()},
            )
            file = path / "diagnostic-60.json" if cycle else path.parents[1] / "diagnostic-00.json"
            if not file.exists():
                trajectories = {str(n): completed(model, s) for n, s in sources.items()}
                write_json(file, dict(version=model_fingerprint(model), rows=trajectories))
            saved = read_json(file)
            if saved["version"] != model_fingerprint(model):
                raise ValueError("Stale critic diagnostics")
            # Initial comparison uses the first on-policy rollout only.
            train = history[: cycle or 1]
            constant = sum(r["positive"] - r["negative"] for r in train) / sum(
                r["episodes"] for r in train
            )
            rows = saved["rows"]
            record["critic"] = dict(
                overall=critic(sum(rows.values(), []), constant),
                sizes={n: critic(v, constant) for n, v in rows.items()},
            )
        scores[key] = record
    write_json(path / "validation_history.json", scores)
    return scores

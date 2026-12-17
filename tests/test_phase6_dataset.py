"""Synthetic correction, leakage prevention, and schema-2 storage round-trip checks."""

import json
import re
from collections import Counter

import pytest
import torch
from torch import nn

from puzzle_pilot.data.integrity import DatasetIntegrityError, sha256_file, verify_dataset
from puzzle_pilot.data.phase6_builder import shard_samples, write_phase6
from puzzle_pilot.data.phase6_config import Phase6Config
from puzzle_pilot.data.phase6_pool import generate_size
from puzzle_pilot.data.phase6_quality import (
    analyze_development,
    training_collection,
    validation_subsets,
)
from puzzle_pilot.data.phase6_reporting import render_quality
from puzzle_pilot.data.policy_collection import collect_corrected, merge_policy_samples
from puzzle_pilot.data.sampling import stratified_samples
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import read_json, read_puzzles, write_json, write_puzzles
from puzzle_pilot.data.torch_dataset import PuzzleDataset
from puzzle_pilot.evaluation.held_out_run import model_fingerprint


class FixedPolicy(nn.Module):
    """Prioritize a known incorrect empty-board proposal on the regression layout."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.arange(16.0), requires_grad=False)
        with torch.no_grad():
            self.bias[2] = 50
        self.feature_batches = 0

    def forward(self, features):
        assert torch.is_inference_mode_enabled() and not self.training
        assert features.shape[1:] == (10, 4, 4)
        self.feature_batches += 1
        return self.bias.expand(len(features), -1)


def _config(tmp_path):
    return Phase6Config(
        "fixture",
        123,
        456,
        str(tmp_path / "dataset"),
        {"4": {"train": 2, "validation": 2, "test": 2}},
        {"4": {"standard": 100}},
        300,
        30,
        samples_per_puzzle=4,
        policy_batch_size=2,
    )


def test_correction_retains_overlap_and_no_impossible_states(verified_solution):
    puzzle = {
        "puzzle_index": 0,
        "fingerprint": verified_solution.puzzle_id,
        "split": "train",
        "regions": verified_solution.empty_board().regions.tolist(),
    }
    model = FixedPolicy()
    before = model_fingerprint(model)
    trace = collect_corrected(model, [(puzzle, verified_solution)], "cpu")[0]
    first, proposal = trace[0]
    assert first.state_id.placed_action_ids == ()
    assert proposal["proposal"] == 2 and proposal["intervention"]
    assert proposal["expert_correction"] == 1
    assert [sample.placed_queen_count for sample, _ in trace] == [0, 1, 2, 3]
    assert trace[1][0].state_id.placed_action_ids == (1,)
    assert {metadata["applied_action"] for _, metadata in trace} == set(
        verified_solution.action_ids
    )
    ordinary = stratified_samples(verified_solution, 4, seed=42)
    merged = merge_policy_samples(ordinary, trace, puzzle)
    shared = next(info for sample, info in merged if sample.state_id == first.state_id)
    assert (
        shared["sources"] == ["stratified", "expert_corrected"] and shared["policy"]["intervention"]
    )
    assert len({sample.state_id for sample, _ in merged}) == len(merged)
    assert model_fingerprint(model) == before and model.bias.grad is None
    with pytest.raises(ValueError, match="training puzzles"):
        collect_corrected(model, [(puzzle | {"split": "test"}, verified_solution)], "cpu")


@pytest.fixture
def dataset(tmp_path):
    config = _config(tmp_path)
    pool = tmp_path / "size_4.json"
    excluded = {"a" * 64}
    generate_size(config, 4, excluded, pool)
    inventory = read_json(pool)
    records = inventory["records"]
    for index, record in enumerate(records):
        record["puzzle_index"] = index
        record["sampling"] = {
            "method": "stratified",
            "samples_per_puzzle": config.samples_per_puzzle,
            "include_empty": True,
            "seed": derive_seed(config.master_seed, "sample", 4, record["fingerprint"]),
        }
    root = tmp_path / "dataset"
    root.mkdir()
    model = FixedPolicy()
    write_phase6(root, config, records, {"4": inventory["groups"]}, sorted(excluded), model, "cpu")
    assert model.feature_batches == 4
    return root, config, records


def test_round_trip_variable_counts_isolates_reserved_and_development(dataset, monkeypatch):
    root, config, records = dataset
    verification = verify_dataset(root, deep=True)
    assert verification.puzzles_verified == 6 and verification.manifest["status"] == "complete"
    assert len({p["fingerprint"] for p in records}) == 6
    assert Counter(p["split"] for p in records) == {"train": 2, "validation": 2, "test": 2}
    assert len(PuzzleDataset(root, "train")) > 0
    assert len(PuzzleDataset(root, "test", verification="none")) == 8
    assert not list((root / "test").glob("*.jsonl"))
    model = FixedPolicy()
    shard_samples([p for p in records if p["split"] == "test"], "test", config, model, "cpu")
    assert model.feature_batches == 0
    from puzzle_pilot.data import phase6_quality

    original = phase6_quality.load_shard

    def guard(path, *args):
        assert path.parent.name != "test"
        return original(path, *args)

    monkeypatch.setattr(phase6_quality, "load_shard", guard)
    quality = analyze_development(root)
    subsets = validation_subsets(root)
    assert quality["overall"]["puzzles"] == 4
    assert {k: len(v) for k, v in subsets.items()} == {
        k: m["states"] for k, m in quality["challenge"].items()
    }
    assert all(set(states) == set(subsets[key]) for key, states in validation_subsets(root).items())
    collection, replays = training_collection(root)
    assert collection["policy"] == 8 and len(replays) == 2
    assert collection["distinct_final"] == (
        collection["stratified"] + collection["policy"] - collection["overlap"]
    )


def test_deep_verifier_rejects_forged_intervention_after_rehash(dataset):
    root, _, _ = dataset
    relative = "train/size_4.provenance.jsonl"
    path = root / relative
    rows = read_puzzles(path)
    intervention = next(r for r in rows if r["policy"] and r["policy"]["intervention"])
    intervention["policy"]["expert_correction"] = intervention["policy"]["proposal"]
    write_puzzles(path, rows)
    checksums = read_json(root / "checksums.json")
    checksums[relative] = sha256_file(path)
    write_json(root / "checksums.json", checksums)
    with pytest.raises(DatasetIntegrityError, match="Invalid expert correction"):
        verify_dataset(root, deep=True)


def test_partial_inventory_is_verifiable_but_not_loadable_for_training(dataset, tmp_path):
    _, config, records = dataset
    root = tmp_path / "partial"
    root.mkdir()
    write_phase6(root, config, records[:-1], {}, [], FixedPolicy(), "cpu")
    report = verify_dataset(root, deep=True)
    assert report.manifest["status"] == "partial" and report.puzzles_verified == 5
    with pytest.raises(ValueError, match="complete dataset"):
        PuzzleDataset(root, "train", verification="none")


def test_quality_report_escapes_inert_data(tmp_path):
    path = tmp_path / "report.html"
    payload = {"sentinel": "</script><script>alert(1)</script>", "replays": []}
    render_quality(path, payload)
    html = path.read_text(encoding="utf-8")
    assert payload["sentinel"] not in html
    assert (
        json.loads(re.search(r'id="data" type="application/json">(.*?)</script>', html)[1])
        == payload
    )

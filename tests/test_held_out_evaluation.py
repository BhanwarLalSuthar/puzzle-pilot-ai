"""Use synthetic puzzles and validation fixtures for the frozen evaluation path."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from puzzle_pilot.evaluation import held_out_run
from puzzle_pilot.evaluation.held_out import (
    PRIMARY,
    PublicPuzzle,
    baseline_episodes,
    held_out_loader,
    public_puzzles,
    record_states,
    score_states,
    summarize_policy,
)
from puzzle_pilot.models import PuzzlePolicyNetwork
from puzzle_pilot.training.run_files import write_json


def test_fingerprint_and_protocol_lock(tmp_path: Path):
    write_json(tmp_path / "manifest.json", {"semantic_fingerprint": "actual"})
    with pytest.raises(ValueError, match="fingerprint"):
        held_out_run.verify_manifest(tmp_path, "wrong")
    held_out_run._lock_protocol(tmp_path, {"primary_epoch": 2})
    before = (tmp_path / "evaluation_protocol.json").read_bytes()
    with pytest.raises(FileExistsError):
        held_out_run._lock_protocol(tmp_path, {"primary_epoch": 3})
    assert (tmp_path / "evaluation_protocol.json").read_bytes() == before


def test_checkpoint_identity_freezes_weights(tmp_path: Path, monkeypatch):
    model = PuzzlePolicyNetwork()
    path = tmp_path / "checkpoints" / "best_kl.pt"
    path.parent.mkdir()
    path.write_bytes(b"fixture identity")
    state = SimpleNamespace(
        model=model,
        purpose=f"{tmp_path.name}/best_kl",
        model_seed=42,
        seed=42,
        experiment_state={"completed_epoch": 4},
        global_step=300,
    )
    monkeypatch.setattr(held_out_run, "load_checkpoint", lambda *args, **kwargs: state)
    with pytest.raises(ValueError, match="identity"):
        held_out_run.load_frozen(tmp_path, PRIMARY, "cpu")
    state.experiment_state["completed_epoch"] = 2
    before = held_out_run.model_fingerprint(model)
    frozen, identity = held_out_run.load_frozen(tmp_path, PRIMARY, "cpu")
    assert identity["parameter_fingerprint"] == before
    assert held_out_run._verify_frozen({PRIMARY: frozen}, {PRIMARY: identity}) == {PRIMARY: before}
    assert not frozen.training and all(
        p.grad is None and not p.requires_grad for p in frozen.parameters()
    )


class ObservablePolicy(nn.Module):
    def forward(self, features):
        assert torch.is_inference_mode_enabled() and not self.training
        assert features.ndim == 4 and features.shape[1] == 10
        return torch.zeros_like(features[:, 0]).flatten(1)


class ObservableBatches(list):
    @property
    def dataset(self):
        return list(range(sum(len(batch["state_id"]) for batch in self)))


def test_recording_requires_only_features_and_ids():
    batch = {"state_id": ["A"], "features": torch.zeros(1, 10, 4, 4)}
    loader = ObservableBatches([batch])
    model = ObservablePolicy()
    assert record_states({PRIMARY: model}, loader, "cpu") == {PRIMARY: {"A": [0.0] * 16}}
    loader.append(batch)
    with pytest.raises(ValueError, match="coverage"):
        record_states({PRIMARY: model}, loader, "cpu")


def test_full_validation_fixture_group_weights_and_unchanged_parameters(torch_dataset_root):
    loader = held_out_loader(torch_dataset_root, "validation")
    puzzles = public_puzzles(torch_dataset_root, "validation")
    model = PuzzlePolicyNetwork().eval().requires_grad_(False)
    before = held_out_run.model_fingerprint(model)
    predictions = record_states({PRIMARY: model}, loader, "cpu")
    grouped, distribution, overall = score_states(predictions, loader, puzzles)
    all_states = overall[PRIMARY]["all"]
    assert all_states["samples"] == len(loader.dataset) == len(distribution)
    assert (
        sum(d["correct"] for d in distribution) / len(distribution) == all_states["top1_accuracy"]
    )
    assert sum(
        v["samples"] for key, v in overall[PRIMARY].items() if key.startswith("remaining_")
    ) == len(distribution)
    assert overall[PRIMARY]["empty"]["samples"] == len(puzzles)
    assert grouped["first"].keys() == grouped[PRIMARY].keys()
    assert held_out_run.model_fingerprint(model) == before
    assert all(p.grad is None for p in model.parameters())
    predictions[PRIMARY].pop(next(iter(predictions[PRIMARY])))
    with pytest.raises(ValueError, match="state IDs"):
        score_states(predictions, loader, puzzles)


def test_matched_baselines_reproduce_and_weight_puzzles_equally(corrected_board):
    puzzle = PublicPuzzle("xy", corrected_board.regions.tolist())
    baseline = baseline_episodes({0: puzzle}, seed=42, trials=8)
    assert baseline == baseline_episodes({0: puzzle}, seed=42, trials=8)
    assert baseline["first"]["xy"]["episodes"] == 1
    assert baseline["first"] == baseline_episodes({0: puzzle}, seed=100, trials=1)["first"]
    assert baseline["forced"]["xy"]["episodes"] == 8
    a = baseline["first"]["xy"] | {"solve_rate": 1.0}
    b = baseline["random"]["xy"] | {"solve_rate": 0.0}
    action = {"samples": 3, "top1_accuracy": 0.5}
    labels = {
        group: action for group in ("all", "mixed_choice", "empty", "no_singleton", "no_forced")
    }
    result = summarize_policy({"A": a, "B": b}, {"A": labels, "B": labels})
    assert result["solve_rate"] == 0.5 and result["episodes"] == 9

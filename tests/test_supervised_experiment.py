"""Exercise epoch weighting, safeguards, checkpoint selection, and report output."""

import json
import re
from dataclasses import replace

import pytest
import torch

from puzzle_pilot.data import torch_dataset
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.models import PuzzlePolicyNetwork
from puzzle_pilot.training import evaluation_step, experiment, make_adamw, merge_metrics, trainer
from puzzle_pilot.training.experiment_config import EarlyStopConfig, EarlyStopping
from puzzle_pilot.training.reporting import generate_report
from puzzle_pilot.training.run_files import history_row, write_history, write_json
from test_experiment_resume import run_config as run_config


def test_early_stopping_threshold_and_minimum():
    config = EarlyStopConfig(patience=2, min_improvement=0.125, min_epochs=4)
    tracker = EarlyStopping()
    assert not tracker.update(0, 1.0, config)
    assert not tracker.update(1, 0.875, config)
    assert tracker.best_kl == 0.875 and tracker.last_improvement == 0
    assert not tracker.update(2, 0.874, config)
    assert tracker.last_improvement == 2 and tracker.stale_epochs == 0
    assert not tracker.update(3, 0.874, config)
    assert tracker.update(4, 0.874, config)
    assert tracker.stale_epochs == 2


def test_choose_checkpoint_uses_actual_minimum_and_solve_tie_break():
    def record(epoch, kl, solved):
        return {
            "epoch": epoch,
            "validation": {"all": {"kl_divergence": kl}},
            "rollout": {"overall": {"solved": solved}},
        }

    history = [record(0, 1, 2), record(1, 0.8, 4), record(2, 0.99999, 5), record(3, 0.9, 5)]
    assert experiment.select_best(history) == {"best_kl": 1, "best_solve": 3}
    assert experiment.select_best(history[:1]) == {"best_kl": 0, "best_solve": 0}
    assert experiment.select_best(history + [record(4, 0.79999, 3)])["best_kl"] == 4


def test_validation_weighting_and_eval_is_read_only(run_config):
    config = replace(run_config, training=replace(run_config.training, batch_size=4))
    validation = trainer.Validation.from_config(config)
    for batch, slices in validation.batches:
        slices["empty_fixture_group"] = torch.zeros_like(batch["board_size"], dtype=torch.bool)
    model = PuzzlePolicyNetwork(config.model)
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    actual = validation.evaluate(model, "cpu")
    rollout = validation.rollout(model, "cpu")
    batches = [
        evaluation_step(model, batch, "cpu", slices=slices) for batch, slices in validation.batches
    ]
    assert len({batch["all"].samples for batch in batches}) > 1
    reference = merge_metrics(batch["all"] for batch in batches)
    assert actual["all"]["cross_entropy"] == pytest.approx(reference.cross_entropy)
    assert actual["all"]["top1_accuracy"] == reference.top1_accuracy
    assert actual["all"]["samples"] == len(trainer.experiment_loader(config, "validation").dataset)
    assert rollout["overall"]["distinct_puzzles"] == len(validation.puzzles)
    assert rollout["overall"]["invalid_action_rate"] == 0
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, before[name], atol=0, rtol=0)
    assert not model.training and all(p.grad is None for p in model.parameters())
    empty = actual["empty_fixture_group"]
    assert empty["samples"] == 0 and empty["top1_accuracy"] is None


def test_train_epoch_counts_weighted_online_metrics(run_config, monkeypatch):
    experiment.configure(run_config.training.seed, "cpu")
    config = replace(run_config.training, batch_size=5)
    loader = trainer.experiment_loader(replace(run_config, training=config), "train")
    model = PuzzlePolicyNetwork(run_config.model)
    optimizer = make_adamw(model, config)
    reference = []
    original = trainer.train_step

    def capture(model, opt, batch, device, config, **kwargs):
        reference.append(evaluation_step(model, batch, device)["all"])
        return original(model, opt, batch, device, config, **kwargs)

    monkeypatch.setattr(trainer, "train_step", capture)
    result = trainer.train_one_epoch(
        model, optimizer, loader, "cpu", config, epoch=3, global_step=9
    )
    assert result["batches"] == len(loader)
    assert result["global_step"] == 9 + len(loader)
    assert result["metrics"]["all"]["samples"] == len(loader.dataset)
    assert result["metrics"]["all"]["kl_divergence"] == pytest.approx(
        merge_metrics(reference).kl_divergence
    )
    assert result["prediction_timing"] == "online_pre_update"

    getitem = torch_dataset.PuzzleDataset.__getitem__

    def duplicate(dataset, index):
        return getitem(dataset, index) | {"state_id": "duplicate"}

    monkeypatch.setattr(torch_dataset.PuzzleDataset, "__getitem__", duplicate)
    with pytest.raises(ValueError, match="coverage"):
        trainer.train_one_epoch(model, optimizer, loader, "cpu", config, epoch=4, global_step=9)


def test_nonfinite_training_preserves_last_and_held_out_isolation(
    tmp_path,
    run_config,
    monkeypatch,
):
    directory = tmp_path / "run"
    directory.mkdir()
    load_shard = torch_dataset.load_shard
    opened = []

    def audited(path, *args):
        opened.append(path.parent.name)
        assert path.parent.name in ("train", "validation")
        return load_shard(path, *args)

    monkeypatch.setattr(torch_dataset, "load_shard", audited)
    experiment.run_experiment(directory, run_config, device="cpu", through_epoch=1)
    path = directory / "checkpoints/last.pt"
    last = path.read_bytes()
    original = experiment.train_one_epoch

    def inject(model, *args, **kwargs):
        handle = next(model.parameters()).register_hook(
            lambda gradient: torch.full_like(gradient, torch.nan)
        )
        try:
            return original(model, *args, **kwargs)
        finally:
            handle.remove()

    monkeypatch.setattr(experiment, "train_one_epoch", inject)
    with pytest.raises(FloatingPointError, match="gradient"):
        experiment.run_experiment(directory, run_config, device="cpu", resume=True)
    assert path.read_bytes() == last
    assert read_json(directory / "summary.json")["completed_epochs"] == 1
    assert set(opened) == {"train", "validation"}


def test_report_cross_checks_csv_and_escapes_embedded_data(tmp_path, run_config):
    experiment.run_experiment(tmp_path, run_config, device="cpu", through_epoch=0)
    environment = read_json(tmp_path / "environment.json")
    payload = "</script><script>alert(1)</script>"
    write_json(tmp_path / "environment.json", environment | {"gpu": payload})
    report = generate_report(tmp_path)
    html = report.read_text(encoding="utf-8")
    data = re.search(r'id="data">(.*?)</script>', html, re.S)[1]
    document = json.loads(data)
    assert payload not in html and document["environment"]["gpu"] == payload
    assert document["rows"][0] == history_row(document["records"][0])
    assert document["rows"][0]["training_cross_entropy"] is None
    with pytest.raises(ValueError, match="contiguous"):
        write_history(tmp_path, document["records"] * 2)
    (tmp_path / "history.csv").write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="histories disagree"):
        generate_report(tmp_path)

"""Collation, CPU-only workers, and selective transfer for independent splits."""

from pathlib import Path

import pytest
import torch

from puzzle_pilot.data.loaders import DEVICE_FIELDS, LoaderConfig, make_loaders, transfer_batch


def test_factory_batches_and_metadata(torch_dataset_root: Path) -> None:
    loaders = make_loaders(torch_dataset_root, LoaderConfig(batch_size=4))
    assert list(loaders) == ["train", "validation", "test"]
    split_ids = {}
    for split, length in (("train", 30), ("validation", 10), ("test", 10)):
        loader = loaders[split]
        ids = []
        for batch in loader:
            sizes = batch["board_size"]
            size = int(sizes[0])
            assert (sizes == size).all()
            assert batch["features"].shape == (len(sizes), 10, size, size)
            torch.testing.assert_close(batch["target_distribution"].sum(1), torch.ones(len(sizes)))
            assert batch["state_id"] and (batch["expert_action_id"] == -1).all()
            ids.extend(batch["state_id"])
        split_ids[split] = set(ids)
        assert len(ids) == len(split_ids[split]) == length
        if split == "train":
            loader.batch_sampler.set_epoch(1)
            assert ids != [key for batch in loader for key in batch["state_id"]]
        else:
            assert ids == [key for batch in loader for key in batch["state_id"]]
    assert len(set.union(*split_ids.values())) == 50


@pytest.mark.parametrize(
    "kwargs",
    [
        {"persistent_workers": True},
        {"prefetch_factor": 2},
        {"worker_timeout": 1},
        {"num_workers": -1},
        {"num_workers": 1, "prefetch_factor": 0},
    ],
)
def test_invalid_loader_configurations(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LoaderConfig(**kwargs)


def test_cpu_transfer_preserves_values_and_leaves_metadata(torch_dataset_root: Path) -> None:
    batch = next(
        iter(
            make_loaders(
                torch_dataset_root,
                LoaderConfig(board_sizes=(4,)),
                verification="none",
            )["validation"]
        )
    )
    sent = transfer_batch(batch, "cpu")
    for key in DEVICE_FIELDS:
        assert torch.equal(sent[key], batch[key])
        assert sent[key].device.type == "cpu"
    for key in batch.keys() - set(DEVICE_FIELDS):
        assert sent[key] is batch[key]


def test_optional_cuda_transfer(torch_dataset_root: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware/runtime is not available in this process")
    batch = next(
        iter(
            make_loaders(
                torch_dataset_root,
                LoaderConfig(board_sizes=(5,), pin_memory=True),
                verification="none",
            )["validation"]
        )
    )
    assert batch["features"].is_pinned()
    sent = transfer_batch(batch, "cuda", non_blocking=True)
    torch.cuda.synchronize()
    for key in DEVICE_FIELDS:
        assert sent[key].device.type == "cuda"
        assert sent[key].dtype == batch[key].dtype
        assert torch.equal(sent[key].cpu(), batch[key])
    assert sent["puzzle_index"] is batch["puzzle_index"]

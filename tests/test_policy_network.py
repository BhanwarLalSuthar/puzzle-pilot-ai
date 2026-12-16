"""Output geometry, registration, initialization, and safe state restoration."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from puzzle_pilot.environment import encode_action
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork

SMALL = PolicyConfig(hidden_channels=8, residual_blocks=2, groups=2)


def test_exact_parameter_count_and_independent_blocks() -> None:
    model = PuzzlePolicyNetwork()
    assert model.trainable_parameter_count() == 301_889
    counts = model.parameter_breakdown()
    assert counts["stem.0"] == 5760 and counts["head"] == 65
    assert sum(counts.values()) == 301_889
    assert sorted(counts.values()).count(128) == 9
    assert sorted(counts.values()).count(36864) == 8
    assert len({p.data_ptr() for p in model.parameters()}) == len(list(model.parameters())) == 29
    assert len({block.conv1.weight.data_ptr() for block in model.trunk}) == 4


@pytest.mark.parametrize("size,batch", [(4, 1), (5, 2), (6, 2), (7, 2), (8, 1), (9, 1), (10, 1)])
def test_variable_board_and_row_major_logits(size: int, batch: int) -> None:
    model = PuzzlePolicyNetwork(SMALL).eval()
    captured = []

    def capture(head, inputs, output) -> None:
        captured.append(output)

    with model.head.register_forward_hook(capture), torch.inference_mode():
        logits = model(torch.rand(batch, 10, size, size))
    assert logits.shape == (batch, size**2)
    assert logits.dtype == torch.float32 and logits.device.type == "cpu"
    assert torch.isfinite(logits).all()
    for row, col in [(0, 1), (1, 0), (size - 1, size - 2)]:
        assert torch.equal(logits[:, encode_action(row, col, size)], captured[0][:, 0, row, col])
    assert not torch.allclose(logits.sum(1), torch.ones(batch))


@pytest.mark.parametrize(
    "shape", [(10, 4, 4), (0, 10, 4, 4), (1, 9, 4, 4), (1, 10, 4, 5), (1, 10, 3, 3)]
)
def test_invalid_feature_dimensions(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="Expected features"):
        PuzzlePolicyNetwork(SMALL)(torch.zeros(shape))


def test_seed_controls_initialization_without_global_rng_changes() -> None:
    before = torch.random.get_rng_state()
    left, right = PuzzlePolicyNetwork(SMALL), PuzzlePolicyNetwork(SMALL)
    other = PuzzlePolicyNetwork(
        PolicyConfig(hidden_channels=8, residual_blocks=2, groups=2, seed=43)
    )
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(
        torch.equal(a, b) for a, b in zip(left.parameters(), right.parameters(), strict=True)
    )
    assert not torch.equal(left.stem[0].weight, other.stem[0].weight)
    assert not left.head.bias.any()
    assert torch.equal(left.stem[1].weight, torch.ones(8))
    features = torch.ones(1, 10, 4, 4)
    first = left(features)
    left.eval()
    assert not left.training and not left.trunk[0].training
    torch.testing.assert_close(first, left(features))
    left.train()
    assert left.training and left.trunk[0].training
    assert all(
        torch.equal(a, b) for a, b in zip(left.parameters(), right.parameters(), strict=True)
    )
    with pytest.raises(TypeError, match="float32"):
        left(features.double())


def test_untrained_state_dict_round_trip(tmp_path: Path) -> None:
    original = PuzzlePolicyNetwork(SMALL).eval()
    destination = tmp_path / "untrained.pt"
    torch.save(
        {"config": asdict(original.config), "state_dict": original.state_dict()}, destination
    )
    saved = torch.load(destination, weights_only=True, map_location="cpu")
    restored = PuzzlePolicyNetwork(replace(PolicyConfig(**saved["config"]), seed=123)).eval()
    assert not torch.equal(original.head.weight, restored.head.weight)
    restored.load_state_dict(saved["state_dict"], strict=True)
    with torch.inference_mode():
        features = torch.rand(2, 10, 6, 6)
        torch.testing.assert_close(original(features), restored(features), atol=0, rtol=0)


def test_cuda_model_execution() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime or hardware unavailable")
    model = PuzzlePolicyNetwork(SMALL).to("cuda").eval()
    with torch.inference_mode():
        output = model(torch.ones(1, 10, 8, 8, device="cuda"))
        assert output.shape == (1, 64) and output.device.type == "cuda"
        assert output.dtype == torch.float32 and torch.isfinite(output).all()

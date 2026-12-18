"""Verify shared architecture, masked policy API and transferable initialized tensors."""

from dataclasses import replace

import pytest
import torch

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import (
    ActorCriticConfig,
    PolicyConfig,
    PuzzleActorCritic,
    PuzzlePolicyNetwork,
)
from puzzle_pilot.models.actor_critic import ValueHead
from puzzle_pilot.rl.actor_critic_checkpoints import (
    restore_actor_critic,
    save_actor_critic,
    synchronize_weights,
    transfer_actor,
)
from puzzle_pilot.rl.actor_critic_diagnostics import diagnostic_gradients
from puzzle_pilot.rl.actor_critic_policy import ActorCriticRolloutPolicy
from puzzle_pilot.rl.distributions import MaskedCategorical


@pytest.fixture
def small_config():
    return ActorCriticConfig(PolicyConfig(hidden_channels=8, groups=2, residual_blocks=1), 8)


@pytest.fixture
def fp32_backend():
    """Match the diagnostic scripts and restore the caller's precision settings."""
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32


@pytest.mark.parametrize(("batch", "size"), [(1, 4), (2, 5), (1, 6), (3, 8)])
def test_shapes_default_parameters_and_original_state_keys(batch, size):
    model = PuzzleActorCritic()
    counts = model.parameter_counts()
    assert counts == {
        "backbone": 301824,
        "actor_head": 65,
        "critic_head": 8321,
        "total": 310210,
    }
    assert model.parameter_bytes() == 1240840
    params = [p for group in model.parameter_groups().values() for p in group]
    assert len({id(p) for p in params}) == len(params) == len(list(model.parameters()))
    assert set(model.actor.state_dict()) == set(PuzzlePolicyNetwork().state_dict())
    features = torch.zeros(batch, 10, size, size)
    calls = []
    hook = model.actor.stem.register_forward_hook(lambda *_: calls.append(1))
    with torch.inference_mode():
        logits, values = model(features)
    hook.remove()
    assert len(calls) == 1
    assert logits.shape == (batch, size**2) and values.shape == (batch,)
    assert model.forward_features(features).shape == (batch, 64, size, size)
    torch.testing.assert_close(logits, model.actor_logits(features))
    torch.testing.assert_close(values, model.value(features))
    model.eval()
    assert not model.actor.training and not model.critic.training
    model.train()
    assert model.actor.training and model.critic.training


def test_critic_pooling_values_and_linear_unconstrained_output():
    head = ValueHead(2, 1, 43)
    features = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    with torch.no_grad():
        head.hidden.weight.fill_(1)
        head.hidden.bias.zero_()
        head.output.weight.fill_(1)
        head.output.bias.zero_()
    assert head(features).tolist() == [17.0]  # mean 1.5 + 5.5 and max 3 + 7


def test_seed_isolation_and_transfer_preserves_source_and_critic_seeds(small_config):
    rng = torch.random.get_rng_state().clone()
    scratch = PuzzleActorCritic(small_config)
    identical = PuzzleActorCritic(small_config)
    diff_actor = replace(small_config, actor=replace(small_config.actor, seed=44))
    changed = PuzzleActorCritic(diff_actor)
    assert model_fingerprint(scratch) == model_fingerprint(identical)
    assert model_fingerprint(scratch.actor) != model_fingerprint(changed.actor)
    assert model_fingerprint(scratch.critic) == model_fingerprint(changed.critic)
    source = PuzzlePolicyNetwork(small_config.actor).eval().requires_grad_(False)
    before = model_fingerprint(source)
    a = transfer_actor(source, small_config)
    b = transfer_actor(source, replace(small_config, critic_seed=44))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert a.actor_source_fingerprint == model_fingerprint(a.actor) == model_fingerprint(b.actor)
    assert before == model_fingerprint(source)
    assert all(p.requires_grad for p in a.parameters()) and not source.training
    assert all(not p.requires_grad for p in source.parameters())
    assert model_fingerprint(a.critic) != model_fingerprint(b.critic)
    for left, right in zip(a.actor.parameters(), source.parameters(), strict=True):
        assert torch.equal(left, right) and left.data_ptr() != right.data_ptr()


def test_action_and_value_rescore_with_gradients_and_reject_illegal(corrected_board, small_config):
    model = PuzzleActorCritic(small_config)
    inputs = torch.from_numpy(encode_state(corrected_board))[None]
    mask = torch.tensor([[True, True] + [False] * 14])
    decisions = model.get_action_and_value(inputs, mask, generator=torch.Generator().manual_seed(5))
    state = torch.Generator().manual_seed(7)
    before = state.get_state().clone()
    replay = model.get_action_and_value(inputs, mask, decisions.actions, generator=state)
    assert torch.equal(state.get_state(), before)
    assert decisions.actions.tolist() == replay.actions.tolist()
    for a, b in zip(decisions[1:], replay[1:], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    dist = MaskedCategorical(model.actor_logits(inputs), mask)
    torch.testing.assert_close(replay.log_probs, dist.log_prob(replay.actions))
    torch.testing.assert_close(replay.entropy, dist.entropy())
    assert replay.log_probs.requires_grad and replay.values.requires_grad
    with pytest.raises(ValueError, match="illegal"):
        model.get_action_and_value(inputs, mask, torch.tensor([2]))
    grads = diagnostic_gradients(model, inputs, mask)
    assert grads["actor"]["critic_head"] is None
    assert grads["critic"]["actor_head"] is None
    assert all(x > 0 for x in grads["combined"].values())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_checkpoint_roundtrip_and_explicit_replica_synchronization(
    tmp_path, small_config, device, fp32_backend
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    original = PuzzleActorCritic(small_config).to(device)
    other = ActorCriticConfig(replace(small_config.actor, seed=7), 8, 8)
    changes = PuzzleActorCritic(other).to(device)
    adapter = ActorCriticRolloutPolicy(original, device="cpu")
    first_version = adapter.identity.version
    version = model_fingerprint(changes)
    assert adapter.synchronize(changes) == version != first_version
    assert first_version == model_fingerprint(original)
    assert adapter.identity.version == version
    replica = PuzzleActorCritic(small_config)
    assert synchronize_weights(replica, changes) == version
    assert replica.config == changes.config
    assert all(
        a.device != b.device or a.data_ptr() != b.data_ptr()
        for a, b in zip(replica.parameters(), changes.parameters(), strict=True)
    )
    path = tmp_path / "initialized.pt"
    assert save_actor_critic(path, changes) == version
    restored = restore_actor_critic(path, "cpu")
    assert model_fingerprint(restored) == version
    assert restored.config == changes.config
    observations = torch.arange(160, dtype=torch.float32).reshape(1, 10, 4, 4) / 160
    with torch.inference_mode():
        for a, b in zip(changes(observations.to(device)), restored(observations), strict=True):
            torch.testing.assert_close(a.cpu(), b, atol=5e-5, rtol=1e-5)
    with pytest.raises(FileExistsError):
        save_actor_critic(path, original)


def test_pretrained_checkpoint_provenance_and_version_are_validated(tmp_path, small_config):
    model = transfer_actor(PuzzlePolicyNetwork(small_config.actor), small_config)
    path = tmp_path / "transferred.pt"
    version = save_actor_critic(path, model)
    restored = restore_actor_critic(path)
    assert restored.initialization_mode == "pretrained_actor"
    assert restored.actor_source_fingerprint == model.actor_source_fingerprint
    assert model_fingerprint(restored) == version
    payload = torch.load(path, weights_only=True)
    assert "optimizer" not in payload
    payload["policy_version"] = "incorrect"
    broken = tmp_path / "invalid.pt"
    torch.save(payload, broken)
    with pytest.raises(ValueError, match="policy version"):
        restore_actor_critic(broken)

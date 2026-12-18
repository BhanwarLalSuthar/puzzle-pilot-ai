"""An independent inference replica for synchronous Actor-Critic collection."""

from contextlib import nullcontext

import torch
from torch import Tensor

from puzzle_pilot.models import PuzzleActorCritic

from .actor_critic_checkpoints import synchronize_weights
from .policies import PolicyIdentity, Profile, RolloutPolicy


class ActorCriticRolloutPolicy(RolloutPolicy):
    """Collect masked actions and values using a versioned CPU or CUDA replica."""

    has_values = True

    def __init__(
        self,
        source: PuzzleActorCritic,
        *,
        device: str = "cpu",
        seed: int = 42,
        stochastic: bool = True,
    ) -> None:
        replica = PuzzleActorCritic(source.config).to(device)
        version = synchronize_weights(replica, source)
        super().__init__(
            PolicyIdentity("actor_critic", version, stochastic),
            model=replica,
            device=device,
            seed=seed,
        )

    def synchronize(self, source: PuzzleActorCritic) -> str:
        """Publish a new replica identity at the boundary between rollouts."""
        version = synchronize_weights(self._model, source)
        self.identity = PolicyIdentity(self.identity.name, version, self.identity.stochastic)
        return version

    def sampling_state(self) -> Tensor:
        """Snapshot the device-local action stream independently of global RNGs."""
        return self._rng.get_state()

    def restore_sampling_state(self, state: Tensor) -> None:
        self._rng.set_state(state)

    @torch.no_grad()
    def behavior_logits(self, observations: Tensor) -> Tensor:
        """Score recorded states without drawing any further actions."""
        return self._model.actor_logits(observations.to(self.device))

    @torch.inference_mode()
    def predict_values(self, observations: Tensor, *, profile: Profile | None = None) -> Tensor:
        """Evaluate outstanding live or truncated successors without action masks."""
        timing = profile or nullcontext
        with timing("bootstrap_h2d"):
            inputs = observations.to(self.device)
        with timing("bootstrap_inference"):
            values = self._model.value(inputs)
        with timing("bootstrap_d2h"):
            return values.float().cpu()

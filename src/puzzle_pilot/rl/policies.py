"""Inference-only policies for Phase 7B rollout collection."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .distributions import MaskedCategorical

type Profile = Callable[[str], AbstractContextManager]


@dataclass(frozen=True, slots=True)
class PolicyIdentity:
    name: str
    version: str
    stochastic: bool


@dataclass(frozen=True, slots=True)
class PolicyOutput:
    actions: Tensor
    log_probs: Tensor
    entropy: Tensor
    values: Tensor | None = None
    probabilities: Tensor | None = None
    categorical_entropy: Tensor | None = None


class RolloutPolicy:
    """Apply a masked uniform law or a frozen model with a private sampling RNG."""

    has_values = False

    def __init__(
        self,
        identity: PolicyIdentity,
        *,
        model: nn.Module | None = None,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        if model is None and (device != "cpu" or not identity.stochastic):
            raise ValueError("Uniform policy is stochastic and runs on the CPU")
        self.identity = identity
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._model = model.eval().requires_grad_(False) if model is not None else None
        if self._model is not None and any(
            p.device != self.device for p in self._model.parameters()
        ):
            raise ValueError("The model must already be on the policy device")
        self._rng = torch.Generator(device=self.device).manual_seed(seed)

    @torch.inference_mode()
    def __call__(
        self,
        features: np.ndarray,
        masks: np.ndarray,
        *,
        details: bool = False,
        profile: Profile | None = None,
    ) -> PolicyOutput:
        """Consume only observable arrays and return CPU policy outputs."""
        timing = profile or nullcontext
        with timing("h2d"):
            legal = torch.from_numpy(masks).to(self.device)
            inputs = torch.from_numpy(features).to(self.device) if self._model is not None else None
        with timing("inference"):
            outputs = self._model(inputs) if self._model is not None else None
            logits, values = outputs if self.has_values else (outputs, None)
        with timing("sampling"):
            if logits is None:
                counts = legal.sum(1)
                if legal.ndim != 2 or legal.dtype != torch.bool or not bool((counts > 0).all()):
                    raise ValueError("Uniform policy needs live Boolean masks")
                probs = legal.float() / counts[:, None]
                actions = torch.multinomial(probs, 1, generator=self._rng).squeeze(1)
                entropy = counts.float().log()
                log_probs = -entropy
                categorical_entropy = entropy
            else:
                dist = MaskedCategorical(logits, legal)
                if self.identity.stochastic:
                    actions = dist.sample(self._rng)
                    log_probs = dist.log_probs.gather(1, actions[:, None]).squeeze(1)
                    entropy = dist.entropy()
                    probs, categorical_entropy = dist.probabilities, entropy
                else:
                    actions = dist.greedy()
                    log_probs = torch.zeros_like(actions, dtype=torch.float32)
                    entropy = torch.zeros_like(log_probs)
                    categorical_entropy = dist.entropy() if details else None
                    probs = torch.zeros_like(dist.probabilities).scatter_(1, actions[:, None], 1)
        with timing("d2h"):
            return PolicyOutput(
                actions.cpu(),
                log_probs.float().cpu(),
                entropy.float().cpu(),
                values=values.float().cpu() if values is not None else None,
                probabilities=probs.cpu() if details else None,
                categorical_entropy=categorical_entropy.cpu()
                if details and categorical_entropy is not None
                else None,
            )

    def predict_values(self, observations: Tensor, *, profile: Profile | None = None) -> Tensor:
        """Report an unsupported value request on a policy with no critic."""
        raise RuntimeError("This rollout policy has no critic")

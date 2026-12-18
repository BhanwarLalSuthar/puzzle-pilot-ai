"""Differentiable legal-only categorical distributions for live policy rows."""

import torch
from torch import Tensor

from puzzle_pilot.models import mask_logits


class MaskedCategorical:
    """Normalize over legal actions and use zero probability on masked cells."""

    def __init__(self, logits: Tensor, legal: Tensor) -> None:
        masked = mask_logits(logits, legal)
        if logits.size(0) == 0 or not bool(torch.isfinite(logits).all() & legal.any(1).all()):
            raise ValueError("Each live row requires finite logits and at least one legal action")
        if masked.dtype in (torch.float16, torch.bfloat16):
            masked = masked.float()
        self.masked_logits = masked
        self.legal = legal
        center = masked - masked.amax(dim=1, keepdim=True)
        # Saturate unrepresentable differences before normalization.
        center = center.clamp_min(torch.finfo(center.dtype).min).masked_fill(~legal, -torch.inf)
        self.log_probs = torch.log_softmax(center, dim=1)
        self.probabilities = self.log_probs.exp()

    def greedy(self) -> Tensor:
        """Use the lowest row-major action at an exact legal tie."""
        return self.masked_logits.argmax(1)

    def sample(self, generator: torch.Generator | None = None) -> Tensor:
        """Draw one action per live row with an optional device-local RNG."""
        return torch.multinomial(self.probabilities, 1, generator=generator).squeeze(1)

    def log_prob(self, actions: Tensor) -> Tensor:
        """Read differentiable log probabilities of legal actions."""
        if (
            actions.shape != (len(self.legal),)
            or actions.dtype != torch.int64
            or actions.device != self.legal.device
        ):
            raise ValueError("Expected one int64 action per row on the policy device")
        if not bool(((actions >= 0) & (actions < self.legal.size(1))).all()):
            raise ValueError("Action outside the categorical space")
        if not bool(self.legal.gather(1, actions[:, None]).all()):
            raise ValueError("Cannot score an illegal selected action")
        return self.log_probs.gather(1, actions[:, None]).squeeze(1)

    def entropy(self) -> Tensor:
        """Compute Shannon entropy in nats with safe zeros on illegal entries."""
        return -(self.probabilities * self.log_probs.masked_fill(~self.legal, 0.0)).sum(1)

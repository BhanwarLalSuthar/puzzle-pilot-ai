"""Legal-only policies with explicit results for terminal rows."""

import torch
from torch import Tensor

NO_LEGAL_ACTION = -1


def mask_logits(logits: Tensor, legal_action_mask: Tensor) -> Tensor:
    """Set illegal logits to negative infinity, including an entirely illegal row."""
    if logits.ndim != 2 or logits.shape[1] == 0 or logits.shape != legal_action_mask.shape:
        raise ValueError("Logits and legal mask must have the same (B, actions) shape")
    if not logits.is_floating_point() or legal_action_mask.dtype != torch.bool:
        raise TypeError("Logits must be floating point and legal mask must be boolean")
    if logits.device != legal_action_mask.device:
        raise ValueError("Logits and legal mask must be on the same device")
    return logits.masked_fill(~legal_action_mask, -torch.inf)


def masked_probabilities(logits: Tensor, legal_action_mask: Tensor) -> Tensor:
    """Softmax of finite legal logits. Terminal rows return all-zero probabilities."""
    masked = mask_logits(logits, legal_action_mask)
    live = legal_action_mask.any(dim=1, keepdim=True)
    safe = torch.where(live, masked, 0.0)
    return safe.softmax(dim=1).masked_fill(~legal_action_mask, 0.0)


def greedy_action(logits: Tensor, legal_action_mask: Tensor) -> Tensor:
    """Pick the lowest-index legal argmax or -1 when no move exists."""
    masked = mask_logits(logits, legal_action_mask)
    return masked.argmax(dim=1).masked_fill(~legal_action_mask.any(dim=1), NO_LEGAL_ACTION)


def sample_action(
    logits: Tensor,
    legal_action_mask: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample each live row and return -1 on terminal rows.

    A supplied generator must match the logits' device. Terminal rows may consume
    RNG draws through a temporary one-hot distribution.
    """
    probabilities = masked_probabilities(logits, legal_action_mask)
    terminal = ~legal_action_mask.any(dim=1)
    # Multinomial needs positive total mass even for rows whose picks we discard.
    dummy = terminal[:, None] & (torch.arange(logits.shape[1], device=logits.device) == 0)
    draws = torch.multinomial(probabilities + dummy, 1, generator=generator).squeeze(1)
    return draws.masked_fill(terminal, NO_LEGAL_ACTION)

"""Observable, legal-only ranking shared by DFS and beam search."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from puzzle_pilot.data.encoding import FeatureChannel, encode_state
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.evaluation.inference_artifact import load_artifact
from puzzle_pilot.models import masked_probabilities

from .types import Candidate, Ranking

# Bind names to the complete checksummed export, including source and tensor identities.
EXPORTS = {
    "V2-D": (
        "puzzlepilot_v2_d",
        "768c0ce85fccf76c3f4dd5052e00bd6518771bce7b3ed231dc9daaa0c23673c0",
    ),
    "RL-P2": (
        "puzzlepilot_rl_p2",
        "2fde5fcc7c7f32c48305fcbc01b5c501cad574f768ee03f03ae807981abffd80",
    ),
}


@dataclass(frozen=True, slots=True)
class Policy:
    """One resident, evaluation-only logit model. Custom models must be state-only."""

    name: str
    model: nn.Module
    device: str = "cpu"

    @classmethod
    def load(cls, name: str, device: str = "cpu", root: Path = Path("artifacts")) -> Policy:
        """Verify the selected identity and restore the portable actor once."""
        folder, expected = EXPORTS[name]
        directory = root / folder
        if sha256_file(directory / "checksums.json") != expected:
            raise ValueError(f"Unexpected {name} export identity")
        return cls(name, load_artifact(directory, device), device)

    def rank(
        self,
        board: PuzzleBoard,
        observation: NDArray[np.float32] | None = None,
        mask: NDArray[np.bool_] | None = None,
    ) -> Ranking:
        """Rank one board, optionally reusing its schema-1 observation and flat legal mask."""
        if observation is None and mask is None:
            return self.rank_batch([encode_state(board)])[0]
        legal = board.get_action_mask()
        if mask is not None and not np.array_equal(legal, mask):
            raise ValueError("Stale action mask")
        features = encode_state(board) if observation is None else observation
        if not np.array_equal(features[FeatureChannel.QUEENS], board.queens) or not np.array_equal(
            features[FeatureChannel.LEGAL_PLACEMENTS].ravel(), legal
        ):
            raise ValueError("Stale observation")
        return self.rank_batch([features])[0]

    @torch.inference_mode()
    def rank_batch(self, observations: list[NDArray[np.float32]]) -> list[Ranking]:
        """Score a homogeneous batch. The encoder embeds the engine mask in channel one."""
        if not observations:
            return []
        if self.model.training:
            raise ValueError("Policy must be in evaluation mode")
        batch = observations[0][None] if len(observations) == 1 else np.stack(observations)
        features = torch.from_numpy(batch).to(self.device)
        legal = features[:, FeatureChannel.LEGAL_PLACEMENTS].flatten(1).bool()
        if features.is_cuda:
            # The context defaults to enabling TF32, even for strict FP32 callers.
            cudnn = torch.backends.cudnn
            with cudnn.flags(
                enabled=cudnn.enabled,
                benchmark=False,
                deterministic=True,
                allow_tf32=cudnn.allow_tf32,
            ):
                logits = self.model(features)
        else:
            logits = self.model(features)
        probabilities = masked_probabilities(logits, legal)
        scores = logits.cpu().numpy()
        probs = probabilities.cpu().numpy()
        rankings = []
        for i, row in enumerate(batch):
            ids = np.flatnonzero(row[FeatureChannel.LEGAL_PLACEMENTS]).tolist()
            if not np.isfinite(scores[i, ids]).all():
                raise ValueError("Non-finite legal logit")
            ids.sort(key=lambda a: (-float(scores[i, a]), a))
            rankings.append(
                tuple(Candidate(a, float(scores[i, a]), float(probs[i, a])) for a in ids)
            )
        return rankings

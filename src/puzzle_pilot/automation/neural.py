"""Browser telemetry for shared frozen actors."""

import math
from dataclasses import asdict

import numpy as np

from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.search import Ranking
from puzzle_pilot.search.actors import MODES, PROFILE, ROOT, Actors, NeuralSolver
from puzzle_pilot.search.engine import NodeTiming

from .result import EpisodeResult

__all__ = ["MODES", "PROFILE", "ROOT", "Actors", "NeuralSolver", "decision_record"]


def decision_record(
    result: EpisodeResult,
    board: PuzzleBoard,
    depth: int,
    action: int,
    ranking: Ranking,
    timing: NodeTiming,
    detailed: bool,
) -> dict:
    """Record only the policy evidence available at this placement prefix."""
    row, col = decode_action(action, board.size)
    legal = np.flatnonzero(board.get_action_mask()).tolist()
    ranked = [asdict(c) for c in ranking]
    if action not in legal or ranking and sorted(c.action for c in ranking) != legal:
        raise ValueError("Policy ranking or choice disagrees with engine mask")
    return dict(
        episode_id=result.episode_id,
        fingerprint=result.fingerprint,
        model=result.model,
        mode=result.mode,
        size=board.size,
        depth=depth,
        legal_actions=legal,
        action=action,
        row=row,
        col=col,
        sampling_seed=result.sampling_seed,
        temperature=result.temperature,
        probability=next((c.probability for c in ranking if c.action == action), None),
        top_three=ranked[:3],
        ranking=ranked if detailed else None,
        entropy_nats=-sum(
            c.probability * math.log(c.probability) for c in ranking if c.probability > 0
        )
        if ranking
        else None,
        click_ms=None,
        verification_ms=None,
        status=None,
        **asdict(timing),
    )

"""Expert-corrected on-policy observations without off-solution actions."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from puzzle_pilot.environment import decode_action
from puzzle_pilot.evaluation.baselines import Observation, forced_actions, singleton_cells
from puzzle_pilot.models import greedy_action, masked_probabilities

from .sample import SamplingMethod, TrainingSample
from .sampling import _make_sample
from .storage import PuzzleRecord, state_digest
from .targets import VerifiedSolution

type PolicyState = tuple[TrainingSample, dict]


def observation_metadata(sample: TrainingSample, regions: np.ndarray) -> dict:
    """Record descriptive state information separately from model inputs."""
    legal = sample.legal_action_mask
    return {
        "fingerprint": sample.puzzle_id,
        "depth": sample.placed_queen_count,
        "remaining": sample.remaining_queen_count,
        "legal_count": int(legal.sum()),
        "correct_count": int(sample.correct_action_mask.sum()),
        "singleton_available": bool(np.any(legal & singleton_cells(regions))),
        "forced_available": bool(forced_actions(Observation(regions, legal)).size),
    }


@torch.inference_mode()
def collect_corrected(
    model: nn.Module,
    puzzles: Sequence[tuple[PuzzleRecord, VerifiedSolution]],
    device: str,
) -> list[list[PolicyState]]:
    """Propose from observable input, then apply only a verified correct placement."""
    if not puzzles:
        return []
    size = puzzles[0][1].size
    if any(
        record["split"] != "train"
        or solution.size != size
        or record["fingerprint"] != solution.puzzle_id
        for record, solution in puzzles
    ):
        raise ValueError("Policy collection requires assigned, homogeneous training puzzles")
    model.eval()
    boards = [solution.empty_board() for _, solution in puzzles]
    traces: list[list[PolicyState]] = [[] for _ in puzzles]
    for _ in range(size):
        # Create observations and targets independently. Only observations reach forward().
        samples = [
            _make_sample(board, solution, SamplingMethod.EXPERT_CORRECTED)
            for board, (_, solution) in zip(boards, puzzles, strict=True)
        ]
        x = torch.from_numpy(np.stack([s.features for s in samples])).to(device)
        legal = torch.from_numpy(np.stack([s.legal_action_mask for s in samples])).to(device)
        logits = model(x)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite frozen model logits in corrected rollout")
        actions = greedy_action(logits, legal)
        probs = masked_probabilities(logits, legal).gather(1, actions[:, None]).flatten()
        for board, sample, trace, proposed, probability in zip(
            boards, samples, traces, actions.tolist(), probs.tolist(), strict=True
        ):
            correct = np.flatnonzero(sample.correct_action_mask).tolist()
            hit = proposed in correct
            action = proposed if hit else correct[0]
            trace.append(
                (
                    sample,
                    {
                        "proposal": proposed,
                        "probability": probability,
                        "proposal_correct": hit,
                        "correct_actions": correct,
                        "expert_correction": None if hit else action,
                        "intervention": not hit,
                        "applied_action": action,
                    },
                )
            )
            board.place_queen(*decode_action(action, size))
    if not all(board.is_solved() for board in boards):
        raise RuntimeError("Expert-corrected trajectory did not solve its puzzle")
    return traces


def merge_policy_samples(
    ordinary: Sequence[TrainingSample],
    policy: Sequence[PolicyState],
    puzzle: PuzzleRecord,
) -> list[tuple[TrainingSample, dict]]:
    """Store one sample per stable state identity with provenance from both sources."""
    if puzzle["split"] != "train":
        raise ValueError("Policy provenance is allowed on training puzzles only")
    regions = np.asarray(puzzle["regions"], dtype=np.intp)
    merged = {sample.state_id: (sample, ["stratified"], None) for sample in ordinary}
    if len(merged) != len(ordinary):
        raise ValueError("Duplicate stratified states")
    policy_seen = set()
    for sample, proposal in policy:
        if sample.state_id in policy_seen:
            raise ValueError("Duplicate state within a policy trajectory")
        policy_seen.add(sample.state_id)
        if sample.state_id in merged:
            original, sources, _ = merged[sample.state_id]
            merged[sample.state_id] = (original, sources + ["expert_corrected"], proposal)
        else:
            merged[sample.state_id] = (sample, ["expert_corrected"], proposal)
    return [
        (
            sample,
            observation_metadata(sample, regions)
            | {
                "state_id": state_digest(sample.state_id).decode("ascii"),
                "puzzle_index": puzzle["puzzle_index"],
                "sources": sources,
                "policy": proposal,
            },
        )
        for sample, sources, proposal in merged.values()
    ]

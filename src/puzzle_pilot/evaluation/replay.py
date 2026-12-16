"""Record observable decisions, then reconstruct and score placement-only traces."""

from time import perf_counter

import numpy as np
import torch
from torch import nn

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.environment import GameStatus, PuzzleBoard, decode_action
from puzzle_pilot.models import greedy_action, masked_probabilities

from .baselines import Observation, forced_actions, rollout_board, singleton_cells


def synchronize(device: str) -> None:
    """Drain queued CUDA work on the evaluation device for wall-clock timings."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def warmup(model: nn.Module, board: PuzzleBoard, device: str, repeats: int) -> None:
    """Warm the batch-one forward path at this spatial size."""
    model.eval()
    features = torch.from_numpy(encode_state(board))[None].to(device)
    for _ in range(repeats):
        model(features)
    synchronize(device)


@torch.inference_mode()
def record_episode(model: nn.Module, regions: list[list[int]], device: str) -> dict:
    """Record the actual greedy choices and separate forward versus episode times."""
    model.eval()
    steps = []

    def select(board: PuzzleBoard) -> int:
        features = torch.from_numpy(encode_state(board))[None].to(device)
        allowed = board.get_action_mask()
        legal = torch.from_numpy(allowed)[None].to(device)
        synchronize(device)
        start = perf_counter()
        logits = model(features)
        synchronize(device)
        milliseconds = (perf_counter() - start) * 1000
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite model logits during replay recording")
        action = int(greedy_action(logits, legal).item())
        probability = masked_probabilities(logits, legal)[0].tolist()
        steps.append(
            {
                "placed": np.flatnonzero(board.queens).tolist(),
                "status": board.status.value,
                "legal": np.flatnonzero(allowed).tolist(),
                "selected": action,
                "probabilities": probability,
                "logits": logits[0].tolist(),
                "forward_ms": milliseconds,
            }
        )
        return action

    episode = rollout_board(PuzzleBoard(regions), select)
    placed = [step["selected"] for step in steps[: episode.moves]]
    steps.append(
        {
            "placed": sorted(placed),
            "status": episode.status.value,
            "legal": [],
            "selected": None,
            "probabilities": None,
        }
    )
    return {
        "regions": regions,
        "size": len(regions),
        "status": episode.status.value,
        "moves": episode.moves,
        "invalid": episode.invalid_action,
        "seconds": episode.seconds,
        "steps": steps,
    }


def inspect_trace(
    trace: dict, solution: list[int], near_tie: float
) -> tuple[dict | None, list[dict]]:
    """Validate replay geometry and classify only decisions up to the first error."""
    board = PuzzleBoard(trace["regions"])
    reference = set(solution)
    reference_board = board.copy()
    for action in solution:
        reference_board.place_queen(*decode_action(action, board.size))
    if not reference_board.is_solved():
        raise ValueError("Offline reference actions must solve the original layout")

    error = None
    decisions = []
    steps = trace["steps"]
    for depth, step in enumerate(steps):
        placed = np.flatnonzero(board.queens).tolist()
        if placed != step["placed"] or board.status.value != step["status"]:
            raise ValueError("Recorded placements or board status do not match reconstruction")
        if depth == len(steps) - 1:
            if step["selected"] is not None or int(board.queen_count) != trace["moves"]:
                raise ValueError("Replay terminal snapshot is inconsistent")
            if trace["status"] != board.status.value or (
                board.status is GameStatus.IN_PROGRESS and not trace["invalid"]
            ):
                raise ValueError("Replay did not reach the recorded outcome")
            break

        allowed = board.get_action_mask()
        legal = np.flatnonzero(allowed)
        action = step["selected"]
        if (
            board.status is not GameStatus.IN_PROGRESS
            or legal.tolist() != step["legal"]
            or action not in legal
        ):
            raise ValueError("Recorded decision is inconsistent with the legal mask")
        logits = np.asarray(step["logits"])
        probabilities = np.asarray(step["probabilities"])
        if (
            logits.shape != allowed.shape
            or not np.isfinite(logits).all()
            or probabilities.shape != allowed.shape
            or np.any(probabilities < 0)
            or np.any(probabilities[~allowed])
            or not np.isclose(probabilities.sum(), 1.0)
        ):
            raise ValueError("Replay logits or probabilities are inconsistent")
        ranked = legal[np.argsort(-logits[legal], kind="stable")].tolist()
        if ranked[0] != action:
            raise ValueError("Recorded action differs from the greedy selection")
        if error is None:
            correct = reference.difference(placed)
            if not correct or any(not allowed[candidate] for candidate in correct):
                raise ValueError("A solution-consistent state must retain legal correct moves")
            obs = Observation.from_board(board)
            forced = forced_actions(obs)
            singleton = legal[singleton_cells(obs.regions)[legal]]
            hit = action in correct
            decisions.append(
                {
                    "depth": depth,
                    "size": board.size,
                    "correct": hit,
                    "forced": bool(forced.size),
                }
            )
            if not hit:
                best = next(candidate for candidate in ranked if candidate in correct)
                gap = float(logits[action] - logits[best])
                error = {
                    "step": depth + 1,
                    "depth": depth,
                    "correctly_placed_before": depth,
                    "selected": action,
                    "selected_probability": float(probabilities[action]),
                    "legal_actions": len(legal),
                    "remaining_correct_actions": len(correct),
                    "correct_probability_mass": float(probabilities[sorted(correct)].sum()),
                    "best_correct_action": best,
                    "best_correct_rank": ranked.index(best) + 1,
                    "logit_gap": gap,
                    "available_singletons": singleton.tolist(),
                    "available_forced": forced.tolist(),
                    "subsequent_moves": trace["moves"] - depth - 1,
                    "flags": {
                        "singleton_ignored": bool(singleton.size and action not in singleton),
                        "forced_ignored": bool(forced.size and action not in forced),
                        "no_forced": not bool(forced.size),
                        "near_tie": gap <= near_tie,
                    },
                }
        board.place_queen(*decode_action(action, board.size))
    if (error is None) != (trace["status"] == GameStatus.SOLVED.value):
        raise ValueError("Reference first-error classification and terminal outcome disagree")
    return error, decisions

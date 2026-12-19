"""Resident portable actors and independent, one-action live inference."""

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.search import (
    Limits,
    Policy,
    Ranking,
    SearchConfig,
    SearchResult,
    Strategy,
    search,
)
from puzzle_pilot.search.engine import NodeTiming

from .browser import elapsed_ms
from .result import EpisodeResult
from .solver import Solver, classical_solver

ROOT = Path(__file__).resolve().parents[3]
PROFILE = ROOT / "configs/search/phase7h2.json"
MODES = {
    "classical": "Classical MRV plan (default)",
    "supervised-greedy": "Live V2-D maximum legal score",
    "rl-greedy": "Live RL-P2 maximum legal score",
    "rl-sampled": "Live seeded sampling from masked RL-P2",
    "supervised-hybrid": "MRV plan with V2-D ranking",
    "rl-hybrid": "MRV plan with RL-P2 ranking",
}


class Actors:
    """Share frozen actors across sessions, keeping sampling streams private."""

    def __init__(self, device: str = "cpu"):
        if device not in ("cpu", "cuda") or device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Select cpu or an available cuda device")
        self.device = device
        profile = json.loads(PROFILE.read_text(encoding="utf8"))
        torch.set_num_threads(profile["torch_threads"])
        hybrid = profile["complete_neural"]
        self.config = SearchConfig(
            strategy=Strategy(hybrid["strategy"]),
            cache=hybrid["cache"],
            limits=Limits(**profile["limits"]),
            trace=True,
        )
        self.policies: dict[str, Policy] = {}

    def load(self, name: str) -> Policy:
        if name not in self.policies:
            policy = Policy.load(name, self.device, ROOT / "artifacts")
            if sum(p.numel() for p in policy.model.parameters()) != 301889:
                raise ValueError(f"Unexpected {name} parameter count")
            self.policies[name] = policy
        return self.policies[name]

    def solver(self, mode: str, seed: int = 42, temperature: float = 1.0) -> Solver | NeuralSolver:
        if mode not in MODES:
            raise ValueError(f"Unknown solver {mode}")
        if mode == "classical":
            return classical_solver(PROFILE)
        if not math.isfinite(temperature) or temperature <= 0 or seed < 0:
            raise ValueError("Use a positive finite temperature and nonnegative sampling seed")
        actor = self.load("V2-D" if mode.startswith("supervised") else "RL-P2")
        return NeuralSolver(
            mode,
            actor,
            self.config if mode.endswith("hybrid") else None,
            seed if mode == "rl-sampled" else None,
            temperature,
        )


@dataclass(frozen=True)
class NeuralSolver:
    mode: str
    actor: Policy
    config: SearchConfig | None
    seed: int | None
    temperature: float

    def plan(self, board: PuzzleBoard, timings: dict[tuple[int, ...], NodeTiming]) -> SearchResult:
        if self.config is None:
            raise ValueError("Live policies cannot plan")
        return search(board, self.config, self.actor, timings=timings)

    def decide(
        self, board: PuzzleBoard, rng: np.random.Generator | None
    ) -> tuple[int, Ranking, NodeTiming]:
        """One legal-only ranking. Policy.rank_batch breaks ties by ascending action ID."""
        started = perf_counter()
        features = encode_state(board)
        timing = NodeTiming(encoding_ms=elapsed_ms(started))
        started = perf_counter()
        ranking = self.actor.rank_batch([features])[0]
        timing.inference_ms = elapsed_ms(started)
        started = perf_counter()
        index = 0
        if rng is not None:
            logits = np.array([c.logit for c in ranking])
            with np.errstate(over="ignore"):
                weights = np.exp((logits - logits.max()) / self.temperature)
            probabilities = weights / weights.sum()
            index = int(rng.choice(len(ranking), p=probabilities))
            ranking = tuple(
                replace(c, probability=float(p))
                for c, p in zip(ranking, probabilities, strict=True)
            )
        action = ranking[index].action
        timing.selection_ms = elapsed_ms(started)
        return action, ranking, timing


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

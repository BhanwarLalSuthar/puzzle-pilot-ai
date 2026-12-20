"""Read-only solver recordings for the local AI Lab."""

from dataclasses import replace
from logging import getLogger
from math import isclose, log
from threading import Lock
from time import perf_counter

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from puzzle_pilot.environment import GameStatus, PuzzleBoard
from puzzle_pilot.search import Ranking, SearchResult, search
from puzzle_pilot.search.actors import MODES, PROFILE, Actors, NeuralSolver, classical_config
from puzzle_pilot.search.engine import NodeTiming
from puzzle_pilot.search.policy import EXPORTS

MAX_NODES = 256
LIVE = {"supervised-greedy", "rl-greedy", "rl-sampled"}


class ModelUnavailable(RuntimeError):
    """Safe public description of a missing or invalid local export."""


class Recording(BaseModel):
    """Only server-owned snapshots and named solvers can enter the lab."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    revision: int = Field(ge=0)
    size: int = Field(ge=4, le=8)
    solvers: list[str] = Field(min_length=1, max_length=2)
    single: bool = False
    seed: int | None = Field(default=None, ge=0, lt=2**53)
    temperature: float | None = Field(default=None, ge=0.1, le=5)
    nodes: int = Field(default=MAX_NODES, ge=1, le=MAX_NODES)

    @model_validator(mode="after")
    def validate_modes(self) -> Recording:
        modes = set(self.solvers)
        if len(modes) != len(self.solvers) or not modes <= MODES.keys():
            raise ValueError("Choose distinct supported solvers")
        if self.single and (len(modes) != 1 or not modes <= LIVE):
            raise ValueError("A single decision requires one live actor")
        if "rl-sampled" not in modes and (self.seed is not None or self.temperature is not None):
            raise ValueError("Only RL Exploration takes sampling parameters")
        if "nodes" in self.model_fields_set and modes <= LIVE:
            raise ValueError("Only search takes a node limit")
        return self


def catalog() -> dict:
    """Report the pinned identities without touching weights."""
    return dict(
        solvers=MODES,
        max_nodes=MAX_NODES,
        models={
            name: dict(
                manifest_sha256=digest, parameters=301889, device="cpu", format="inference-v1"
            )
            for name, (_, digest) in EXPORTS.items()
        },
    )


def decision(
    board: PuzzleBoard,
    path: tuple[int, ...],
    action: int,
    ranking: Ranking,
    timing: NodeTiming | None,
    *,
    planning: bool,
) -> dict:
    """Attach the complete distribution to its pre-placement position only."""
    legal = np.flatnonzero(board.get_action_mask()).tolist()
    if action not in legal:
        raise ValueError("Illegal proposal")
    if timing is not None and (
        sorted(c.action for c in ranking) != legal
        or not isclose(sum(c.probability for c in ranking), 1, abs_tol=1e-5)
    ):
        raise ValueError("Ranking disagrees with legal mask")
    row = action // board.size
    return dict(
        kind="place",
        path=path,
        action=action,
        ranking=[dict(action=c.action, probability=c.probability) for c in ranking],
        inference_ms=timing.inference_ms if timing else None,
        entropy=-sum(c.probability * log(c.probability) for c in ranking if c.probability > 0)
        if ranking
        else None,
        candidates=[a for a in legal if a // board.size == row] if planning else [],
    )


def live(board: PuzzleBoard, solver: NeuralSolver, single: bool) -> dict:
    """Roll forward one decision at a time, without retries or search."""
    stream = np.random.default_rng(solver.seed) if solver.seed is not None else None
    frames = []
    path = ()
    while board.status == GameStatus.IN_PROGRESS:
        action, ranking, timing = solver.decide(board, stream)
        frames.append(decision(board, path, action, ranking, timing, planning=False))
        board.place_queen(*divmod(action, board.size))
        path += (action,)
        if single:
            break
    return dict(
        status=board.status.value,
        frames=frames,
        actions=path,
        exploration=[],
        inference_ms=sum(f["inference_ms"] for f in frames),
        evaluations=len(frames),
        search=None,
    )


def planning(
    board: PuzzleBoard, result: SearchResult, timings: dict[tuple[int, ...], NodeTiming]
) -> dict:
    """Replay actual MRV events and index the verified plan by its exact prefixes."""
    rankings = {}
    placements = {}
    exploration = []
    expanded = 0
    for event in result.trace:
        path = event.path
        if event.kind == "expand":
            expanded += 1
        elif event.kind == "rank":
            rankings[path] = event.ranking
        elif event.kind == "place":
            prefix, action = path[:-1], path[-1]
            frame = decision(
                board, prefix, action, rankings.get(prefix, ()), timings.get(prefix), planning=True
            )
            frame["expanded"] = expanded
            placements[path] = frame
            exploration.append(frame)
            board.place_queen(*divmod(action, board.size))
        elif event.kind == "reject":
            exploration.append(dict(kind="reject", path=path, expanded=expanded))
        elif event.kind == "backtrack":
            board.remove_queen(*divmod(path[-1], board.size))
            exploration.append(
                dict(kind="backtrack", path=path[:-1], removed=path[-1], expanded=expanded)
            )
    stats = result.stats
    actions = result.actions
    return dict(
        status=result.status,
        actions=actions,
        exploration=exploration,
        frames=[placements[actions[: i + 1]] for i in range(len(actions))],
        evaluations=stats.evaluations,
        inference_ms=sum(t.inference_ms for t in timings.values()) if result.model else None,
        search=dict(
            expanded=stats.expanded,
            generated=stats.generated,
            backtracks=stats.backtracks,
            pruned=stats.pruned,
            planning_ms=stats.elapsed_seconds * 1000,
            budget=result.budget,
        ),
    )


class Lab:
    """Serialize CPU work and lazy cache writes independently of the session lock."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.actors: Actors | None = None

    def record(self, board: PuzzleBoard, options: Recording) -> list[dict]:
        with self.lock:
            if self.actors is None:
                self.actors = Actors()
            return [self._run(board.copy(), mode, options) for mode in options.solvers]

    def _run(self, board: PuzzleBoard, mode: str, options: Recording) -> dict:
        assert self.actors is not None
        solver = None
        if mode != "classical":
            name = "V2-D" if mode.startswith("supervised") else "RL-P2"
            cached = name in self.actors.policies
            try:
                solver = self.actors.solver(
                    mode, options.seed if options.seed is not None else 42, options.temperature or 1
                )
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                folder, _ = EXPORTS[name]
                raise ModelUnavailable(
                    f"{name} is unavailable. Restore a verified export in artifacts/{folder} "
                    "or select Classical MRV."
                ) from exc
            if not cached:
                getLogger("uvicorn.error").info("Loaded verified Lab actor %s", name)
        start = perf_counter()
        if isinstance(solver, NeuralSolver) and solver.config is None:
            trace = live(board, solver, options.single)
        else:
            timings = {}
            actor = solver.actor if isinstance(solver, NeuralSolver) else None
            config = (
                solver.config if isinstance(solver, NeuralSolver) else classical_config(PROFILE)
            )
            assert config is not None
            # Bound the DFS event stream at its source, including unsuccessful branches.
            limits = replace(
                config.limits,
                expanded=options.nodes,
                generated=MAX_NODES,
                evaluations=MAX_NODES,
                table_capacity=MAX_NODES,
            )
            result = search(
                board,
                replace(config, limits=limits, trace=True),
                actor,
                timings=timings if actor else None,
            )
            trace = planning(board, result, timings)
        return dict(mode=mode, total_ms=(perf_counter() - start) * 1000, **trace)


lab = Lab()

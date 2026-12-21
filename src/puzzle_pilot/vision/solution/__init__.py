"""Pixel-only recognition and independently verified screenshot solutions."""

from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from threading import Lock
from time import perf_counter
from uuid import uuid4

import torch

from puzzle_pilot.environment import GameStatus, PuzzleBoard, decode_action
from puzzle_pilot.search import Status, search
from puzzle_pilot.search.actors import MODES, PROFILE, Actors, classical_config, live_steps
from puzzle_pilot.search.policy import EXPORTS

from ..geometry import Cell, Point, Rect
from ..recognition import Flags, Observation, Outcome, recognize
from ..recognition.regions import Matrix
from .annotation import Overlay, annotate
from .image_io import decode_image

type Coordinate = tuple[int, int]


@dataclass(frozen=True, slots=True)
class SolveOptions:
    device: str = "cpu"
    sampling_seed: int | None = None
    temperature: float | None = None
    overlay: Overlay = Overlay.NONE
    numbered: bool = True

    def validate(self, solver: str, operation: str = "solve") -> None:
        if solver not in MODES:
            raise ValueError("Choose a supported solver.")
        if operation not in {"solve", "observe", "step"}:
            raise ValueError("Unknown vision operation.")
        if operation == "step" and solver not in {"supervised-greedy", "rl-greedy", "rl-sampled"}:
            raise ValueError("Step requires a live neural policy.")
        if self.device not in ("cpu", "cuda") or (
            self.device == "cuda" and not torch.cuda.is_available()
        ):
            raise ValueError("Select cpu or an available cuda device.")
        if solver != "rl-sampled" and (
            self.sampling_seed is not None or self.temperature is not None
        ):
            raise ValueError("Sampling settings require rl-sampled.")
        seed = self.sampling_seed
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**53):
            raise ValueError("Sampling seed must be an integer from 0 to 2^53-1.")
        temp = self.temperature
        if temp is not None and (
            type(temp) not in (int, float) or not 0.1 <= temp <= 5 or not isfinite(temp)
        ):
            raise ValueError("Temperature must be finite and between 0.1 and 5.")
        Overlay(self.overlay)


@dataclass(frozen=True, slots=True)
class Placement:
    order: int
    action: int
    row: int
    col: int
    center: Point


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    name: str
    manifest_sha256: str


@dataclass(slots=True)
class ScreenshotSolutionResult:
    request_id: str
    solver: str
    device: str
    image_width: int
    image_height: int
    recognition_status: str
    geometry_status: str
    size: int | None
    board_rect: Rect | None
    cells: tuple[Cell, ...]
    regions: Matrix | None
    existing_queens: tuple[Coordinate, ...]
    notes: tuple[Coordinate, ...]
    uncertain_cells: tuple[Coordinate, ...]
    uncertain_boundaries: tuple[tuple[int, int], ...]
    overall_status: str = "RECOGNITION_REJECTED"
    solver_status: str = "NOT_RUN"
    initial_board_status: str | None = None
    verification_status: str = "NOT_VERIFIED"
    failure_reason: str | None = None
    model: ModelIdentity | None = None
    placements: tuple[Placement, ...] = ()
    final_queens: tuple[Coordinate, ...] = ()
    sampling_seed: int | None = None
    temperature: float | None = None
    statistics: dict = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    annotation_png: bytes | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        """Serialize metadata and leave optional image bytes to the caller."""
        data = asdict(self)
        data.pop("annotation_png")
        return data


def coordinates(flags: Flags | None) -> tuple[Coordinate, ...]:
    return tuple(
        (r, c) for r, row in enumerate(flags or ()) for c, value in enumerate(row) if value
    )


def verify_solution(
    observation: Observation, actions: tuple[int, ...]
) -> tuple[tuple[Placement, ...], tuple[Coordinate, ...]]:
    """Replay from the recognized initial state and validate the pixel mapping."""
    board = observation.to_board()
    existing = coordinates(observation.queens)
    placements = []
    for order, action in enumerate(actions, 1):
        row, col = decode_action(action, board.size)
        cell = observation.geometry.cells[action]
        if (row, col) != (cell.row, cell.col) or cell.center != cell.rect.center:
            raise ValueError("Placement does not map to a recognized cell.")
        board.place_queen(row, col)
        placements.append(Placement(order, action, row, col, cell.center))
    final = tuple((int(r), int(c)) for r, c in zip(*board.queens.nonzero(), strict=True))
    if not board.is_solved() or not set(existing).issubset(final):
        raise ValueError("Replay did not solve the recognized board and preserve existing queens.")
    return tuple(placements), final


_FAILURES = {
    "OBSERVABLE_DEAD_END": "The recognized position has no legal placements.",
    "NEURAL_DEAD_END": "The policy reached a dead end on its chosen path.",
    Status.PROVEN_UNSOLVABLE: "Complete search exhausted every completion of this position.",
    Status.RESTRICTED_SEARCH_EXHAUSTED: "Search exhausted its restricted action set.",
    Status.BUDGET_EXHAUSTED: "Search reached a configured limit.",
}


class ScreenshotSolver:
    """Hold verified actors in process memory with serialized cache initialization."""

    def __init__(self) -> None:
        self._actors: dict[str, Actors] = {}
        self._lock = Lock()

    def select(self, solver: str, device: str, seed: int | None, temperature: float | None):
        with self._lock:
            if device not in self._actors:
                self._actors[device] = Actors(device)
            return self._actors[device].solver(
                solver, 42 if seed is None else seed, 1.0 if temperature is None else temperature
            )

    def _solve(
        self, board: PuzzleBoard, result: ScreenshotSolutionResult, single: bool
    ) -> tuple[int, ...]:
        mode = result.solver
        actor = None
        if mode == "classical":
            config = classical_config(PROFILE)
        else:
            started = perf_counter()
            try:
                policy = self.select(mode, result.device, result.sampling_seed, result.temperature)
            except OSError, ValueError, KeyError, RuntimeError:
                name = "V2-D" if mode.startswith("supervised") else "RL-P2"
                folder, _ = EXPORTS[name]
                result.solver_status = "MODEL_UNAVAILABLE"
                result.failure_reason = f"Restore the verified {name} export at artifacts/{folder}."
                return ()
            finally:
                result.timings_ms["model_load"] = (perf_counter() - started) * 1000
            actor = policy.actor
            result.model = ModelIdentity(actor.name, EXPORTS[actor.name][1])
            config = policy.config
        if config is None:
            actions = []
            for action, ranking, timing in live_steps(board, policy):
                actions.append(action)
                result.timings_ms["inference"] += timing.inference_ms
                if single:
                    probability = next(c.probability for c in ranking if c.action == action)
                    result.statistics = dict(
                        evaluations=1, forward_calls=1, probability=probability
                    )
                    result.solver_status = "ACTION_SELECTED"
                    row, col = divmod(action, board.size)
                    result.placements = (
                        Placement(1, action, row, col, result.cells[action].center),
                    )
                    return ()
            result.statistics = dict(evaluations=len(actions), forward_calls=len(actions))
            result.solver_status = Status.SOLVED if board.is_solved() else "NEURAL_DEAD_END"
            return tuple(actions)
        timings = {} if actor else None
        found = search(board, replace(config, trace=False), actor, timings=timings)
        result.solver_status = found.status
        result.statistics = dict(asdict(found.stats), budget=found.budget)
        result.timings_ms["search"] = found.stats.elapsed_seconds * 1000
        if timings is not None:
            result.timings_ms["inference"] = sum(node.inference_ms for node in timings.values())
        return found.actions

    def solve_image(
        self,
        image: bytes,
        solver: str = "classical",
        options: SolveOptions = SolveOptions(),
        *,
        media_type: str | None = None,
        operation: str = "solve",
    ) -> ScreenshotSolutionResult:
        """Observe pixels, select one legal action, or verify a full plan."""
        options.validate(solver, operation)
        start = perf_counter()
        pixels = decode_image(image, media_type)
        decoded = perf_counter()
        obs = recognize(pixels)
        recognized = perf_counter()
        geometry = obs.geometry
        result = ScreenshotSolutionResult(
            uuid4().hex,
            solver,
            options.device,
            pixels.shape[1],
            pixels.shape[0],
            obs.status,
            geometry.status,
            geometry.size,
            geometry.outer,
            geometry.cells,
            obs.regions,
            coordinates(obs.queens),
            coordinates(obs.notes),
            obs.uncertain_cells,
            obs.uncertain_boundaries,
            failure_reason=obs.reason or None,
            timings_ms=dict(
                decode=(decoded - start) * 1000,
                recognition=(recognized - decoded) * 1000,
                **{f"recognition_{k}": v for k, v in obs.timings_ms.items() if k != "total"},
                board_setup=0.0,
                model_load=0.0,
                solver=0.0,
                inference=0.0,
                search=0.0,
                verification=0.0,
                annotation=0.0,
            ),
        )
        if solver == "rl-sampled":
            result.sampling_seed = 42 if options.sampling_seed is None else options.sampling_seed
            result.temperature = 1.0 if options.temperature is None else options.temperature
        if obs.status == Outcome.RECOGNIZED:
            board = obs.to_board()
            result.initial_board_status = board.status.value
            solve_start = perf_counter()
            result.timings_ms["board_setup"] = (solve_start - recognized) * 1000
            actions = ()
            if operation == "observe":
                result.overall_status = "OBSERVED"
                result.timings_ms["total"] = (perf_counter() - start) * 1000
                return result
            if board.status == GameStatus.SOLVED:
                result.solver_status = "ALREADY_SOLVED"
            elif board.status == GameStatus.DEAD_END:
                result.solver_status = "OBSERVABLE_DEAD_END"
            else:
                actions = self._solve(board, result, operation == "step")
            verify_start = perf_counter()
            result.timings_ms["solver"] = (verify_start - solve_start) * 1000
            if result.solver_status == "ACTION_SELECTED":
                result.overall_status = "ACTION_SELECTED"
            elif result.solver_status in {Status.SOLVED, "ALREADY_SOLVED"}:
                try:
                    result.placements, result.final_queens = verify_solution(obs, actions)
                except (ValueError, IndexError) as exc:
                    result.verification_status = result.overall_status = "VERIFICATION_FAILED"
                    result.failure_reason = str(exc)
                else:
                    result.verification_status = "VERIFIED"
                    result.overall_status = "VERIFIED_SOLUTION"
                result.timings_ms["verification"] = (perf_counter() - verify_start) * 1000
            else:
                result.overall_status = "SOLVER_FAILED"
                if result.failure_reason is None:
                    result.failure_reason = _FAILURES[result.solver_status]
        annotation_start = perf_counter()
        result.annotation_png = annotate(
            pixels,
            obs,
            tuple(p.action for p in result.placements),
            result.verification_status == "VERIFIED",
            options.overlay,
            options.numbered,
        )
        end = perf_counter()
        result.timings_ms["annotation"] = (end - annotation_start) * 1000
        result.timings_ms["total"] = (end - start) * 1000
        return result


solve_image = ScreenshotSolver().solve_image

"""Compose generation, observation, planning, clicks and reporting."""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from playwright.sync_api import Error, Page, TimeoutError

from puzzle_pilot.environment import GameStatus, PuzzleBoard
from puzzle_pilot.generation.canonical import puzzle_fingerprint
from puzzle_pilot.search import Status
from puzzle_pilot.search.engine import NodeTiming

from .browser import START_HELP, BrowserOptions, browser_error, elapsed_ms, open_app
from .executor import place, read
from .neural import NeuralSolver, decision_record
from .observation import Observation
from .result import AgentError, EpisodeResult, Outcome
from .solver import Solver, validate_plan


def start_puzzle(page: Page, options: BrowserOptions, result: EpisodeResult) -> Observation:
    """Use a seeded entry when requested, or generate with normal controls."""
    at = perf_counter()
    try:
        if result.seed is not None:
            open_app(page, options, result.size, result.seed)
            observation = read(page, result)
        else:
            open_app(page, options)
            initial = read(page, result)
            at = perf_counter()
            if initial.size != result.size:
                page.get_by_test_id("size-selector").select_option(str(result.size))
            else:
                page.get_by_test_id("new-puzzle").click()
            observation = read(page, result, previous=initial, replacement=True)
            if observation.puzzle_id == initial.puzzle_id:
                raise AgentError(
                    Outcome.SERVICE_UNAVAILABLE, observation.message + " " + START_HELP
                )
    except TimeoutError as exc:
        result.timeouts += 1
        raise AgentError(Outcome.SERVICE_UNAVAILABLE, "Puzzle did not load. " + START_HELP) from exc
    finally:
        result.generation_ms = elapsed_ms(at)
    if observation.size != result.size or observation.count or observation.revision:
        raise AgentError(
            Outcome.STATE_MISMATCH, "Expected a new empty puzzle at the requested size"
        )
    return observation


def run_episode(
    page: Page,
    options: BrowserOptions,
    solver: Solver | NeuralSolver,
    result: EpisodeResult,
    output: Path,
    label: str,
    *,
    fresh: bool = True,
    expected_layout: dict | None = None,
    detailed: bool = False,
    verbose: bool = False,
    screenshots: bool = False,
    trace: bool = False,
    keep_success_trace: bool = False,
) -> EpisodeResult:
    """Solve a fresh or existing rendered board, preserving user placements."""
    at = perf_counter()
    capture_ms = 0.0
    tracing = False
    result.episode_id = label
    if isinstance(solver, NeuralSolver):
        result.model = solver.actor.name
        result.mode = solver.mode
        if solver.seed is not None:
            result.sampling_seed = solver.seed
            result.temperature = solver.temperature

    def capture(stage: str) -> None:
        nonlocal capture_ms
        started = perf_counter()
        path = output / "screenshots" / f"{label}-{stage}.png"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=path, timeout=options.timeout_ms)
            result.artifacts.append(str(path))
        except (Error, OSError) as exc:
            result.artifact_errors.append(str(exc))
        finally:
            capture_ms += elapsed_ms(started)

    try:
        if trace:
            page.context.tracing.start(screenshots=True, snapshots=True)
            tracing = True
        observed = start_puzzle(page, options, result) if fresh else read(page, result)
        result.puzzle_id = observed.puzzle_id
        result.completion_dialog = observed.completion_dialog
        started = perf_counter()
        try:
            board = observed.to_board()
        except ValueError as exc:
            raise AgentError(Outcome.MALFORMED_BOARD, str(exc)) from exc
        finally:
            result.reconstruction_ms += elapsed_ms(started)
        result.fingerprint = puzzle_fingerprint(observed.regions)

        if expected_layout is not None and (
            result.fingerprint != expected_layout["fingerprint"]
            or board.regions.tolist() != expected_layout["regions"]
        ):
            raise AgentError(Outcome.STATE_MISMATCH, "Rendered layout differs from inventory")
        if screenshots:
            capture("initial")
        if observed.status == GameStatus.SOLVED:
            result.outcome = Outcome.ALREADY_SOLVED
        elif observed.status == GameStatus.DEAD_END:
            result.outcome = Outcome.DEAD_END
            result.detail = observed.message
        else:
            _play(
                page,
                options,
                solver,
                result,
                board,
                observed,
                detailed or trace,
                verbose,
                capture if screenshots else None,
            )
        if screenshots and result.outcome == Outcome.DEAD_END:
            capture("dead-end")
        if screenshots and result.completed:
            capture("completed")
    except (AgentError, Error) as exc:
        failure = exc if isinstance(exc, AgentError) else browser_error(exc, page)
        result.outcome, result.detail = failure.outcome, str(failure)
        if result.outcome == Outcome.TIMEOUT:
            result.timeouts = max(result.timeouts, 1)
        if result.outcome in (Outcome.STALE_PUZZLE, Outcome.STATE_MISMATCH):
            result.state_mismatches += 1
        # Retain the last coherent snapshot plus a screenshot of the failure.
        capture("failure")
    finally:
        result.total_ms = elapsed_ms(at) - capture_ms
        if tracing:
            try:
                if not result.completed or keep_success_trace:
                    folder = "traces" if result.completed else "failure_traces"
                    path = output / folder / f"{label}.zip"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    page.context.tracing.stop(path=path)
                    result.artifacts.append(str(path))
                else:
                    page.context.tracing.stop()
            except (Error, OSError) as exc:
                result.artifact_errors.append(str(exc))
    return result


def _play(
    page: Page,
    options: BrowserOptions,
    solver: Solver | NeuralSolver,
    result: EpisodeResult,
    board: PuzzleBoard,
    observed: Observation,
    detailed: bool,
    verbose: bool,
    capture: Callable[[str], None] | None,
) -> None:
    """Feed live decisions or verified plan steps to the same guarded click loop."""
    live = isinstance(solver, NeuralSolver) and solver.config is None
    rng = np.random.default_rng(result.sampling_seed) if result.sampling_seed is not None else None
    timings = {}
    rankings = {}
    actions = ()
    if not live:
        started = perf_counter()
        plan = (
            solver.plan(board.copy(), timings)
            if isinstance(solver, NeuralSolver)
            else solver(board.copy())
        )
        result.solving_ms = elapsed_ms(started)
        result.neural_calls = plan.stats.forward_calls
        result.encoding_ms = sum(t.encoding_ms for t in timings.values())
        result.inference_ms = sum(t.inference_ms for t in timings.values())
        result.planning = dict(status=plan.status, budget=plan.budget, **asdict(plan.stats))
        rankings = {e.path: e.ranking for e in plan.trace if e.kind == "rank"}
        if detailed:
            result.planning["rankings"] = [asdict(e) for e in plan.trace if e.kind == "rank"]
        if plan.status == Status.PROVEN_UNSOLVABLE:
            result.outcome = Outcome.UNSOLVABLE
            result.detail = "The current legal placements have no completion"
        elif plan.status != Status.SOLVED:
            raise AgentError(Outcome.SEARCH_LIMIT, f"{plan.status} ({plan.budget})")
        else:
            try:
                validate_plan(board, plan.actions)
            except ValueError as exc:
                result.invalid_actions += 1
                raise AgentError(Outcome.INVALID_PLAN, str(exc)) from exc
            actions = plan.actions
    index = 0
    while observed.status == GameStatus.IN_PROGRESS and (live or index < len(actions)):
        if live:
            if index:
                started = perf_counter()
                try:
                    board = observed.to_board()
                except ValueError as exc:
                    raise AgentError(Outcome.MALFORMED_BOARD, str(exc)) from exc
                result.reconstruction_ms += elapsed_ms(started)
            action, ranking, timing = solver.decide(board, rng)
            result.neural_calls += 1
            result.encoding_ms += timing.encoding_ms
            result.inference_ms += timing.inference_ms
        else:
            prefix = actions[:index]
            action = actions[index]
            ranking = rankings.get(prefix, ())
            timing = timings.get(prefix, NodeTiming())
        try:
            decision = decision_record(
                result, board, observed.count, action, ranking, timing, detailed
            )
        except ValueError as exc:
            result.invalid_actions += 1
            raise AgentError(Outcome.INVALID_PLAN, str(exc)) from exc
        result.decisions.append(decision)
        if verbose:
            top = [(c.action, round(c.probability, 4)) for c in ranking[:3]]
            print(f"depth {observed.count} | action {action} | top legal {top}", flush=True)
        started = perf_counter()
        try:
            observed = place(page, observed, board, action, result, options.delay_ms)
            decision["status"] = observed.status.value
        finally:
            result.execution_ms += elapsed_ms(started)
            if len(result.click_ms) > index:
                decision["click_ms"] = result.click_ms[index]
                decision["verification_ms"] = result.verification_ms[index]
        index += 1
        if capture and index == 1 and not board.is_solved():
            capture("partial")
    result.completion_dialog = observed.completion_dialog
    if observed.status == GameStatus.SOLVED:
        result.outcome = Outcome.SOLVED
    elif observed.status == GameStatus.DEAD_END:
        result.outcome = Outcome.DEAD_END
        result.detail = observed.message

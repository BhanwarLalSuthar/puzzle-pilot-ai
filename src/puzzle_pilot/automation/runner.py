"""Compose generation, observation, planning, clicks and reporting."""

from pathlib import Path
from time import perf_counter

from playwright.sync_api import Error, Page, TimeoutError

from puzzle_pilot.environment import GameStatus
from puzzle_pilot.generation.canonical import puzzle_fingerprint
from puzzle_pilot.search import Status

from .browser import START_HELP, BrowserOptions, browser_error, elapsed_ms, open_app
from .executor import place, read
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
    solver: Solver,
    result: EpisodeResult,
    output: Path,
    label: str,
    *,
    fresh: bool = True,
    screenshots: bool = False,
    trace: bool = False,
    keep_success_trace: bool = False,
) -> EpisodeResult:
    """Solve a fresh or existing rendered board, preserving user placements."""
    at = perf_counter()
    capture_ms = 0.0
    tracing = False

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

        if screenshots:
            capture("initial")
        if observed.status == GameStatus.SOLVED:
            result.outcome = Outcome.ALREADY_SOLVED
        elif observed.status == GameStatus.DEAD_END:
            result.outcome = Outcome.DEAD_END
            result.detail = observed.message
        else:
            started = perf_counter()
            plan = solver(board.copy())
            result.solving_ms = elapsed_ms(started)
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
                for index, action in enumerate(plan.actions):
                    started = perf_counter()
                    try:
                        observed = place(page, observed, board, action, result, options.delay_ms)
                    finally:
                        result.execution_ms += elapsed_ms(started)
                    if screenshots and index == 0 and not board.is_solved():
                        capture("partial")
                result.completion_dialog = observed.completion_dialog
                result.outcome = Outcome.SOLVED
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

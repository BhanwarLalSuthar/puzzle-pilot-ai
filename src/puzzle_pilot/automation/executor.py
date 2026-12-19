"""Execute one verified placement per browser click."""

from dataclasses import asdict
from time import perf_counter, sleep

from playwright.sync_api import Page, TimeoutError

from puzzle_pilot.environment import PuzzleBoard, decode_action

from .browser import elapsed_ms, tool
from .extractor import BOARD, observe
from .observation import Observation
from .result import AgentError, EpisodeResult, Outcome


def read(page: Page, result: EpisodeResult, **kwargs) -> Observation:
    timings: list[float] = []
    try:
        observed = observe(page, timings=timings, **kwargs)
    finally:
        result.extraction_ms += sum(timings)
    record = asdict(observed)
    record["status"] = observed.status.value
    if not result.observations or result.observations[-1] != record:
        result.observations.append(record)
    return observed


def require_same_puzzle(expected: Observation, actual: Observation) -> None:
    if (expected.puzzle_id, expected.regions) != (actual.puzzle_id, actual.regions):
        raise AgentError(Outcome.STALE_PUZZLE, "The rendered puzzle was replaced")


def _verify_start(expected: Observation, actual: Observation, result: EpisodeResult) -> None:
    require_same_puzzle(expected, actual)
    result.unexpected_removals += len(set(expected.queens) - set(actual.queens))
    if (expected.revision, expected.queens, expected.notes, expected.status) != (
        actual.revision,
        actual.queens,
        actual.notes,
        actual.status,
    ):
        raise AgentError(Outcome.STATE_MISMATCH, "Board changed before placement")


def place(
    page: Page,
    prior: Observation,
    board: PuzzleBoard,
    action: int,
    result: EpisodeResult,
    delay_ms: int,
) -> Observation:
    """Click once, then compare the settled DOM with an engine prediction."""
    if delay_ms:
        sleep(delay_ms / 1000)
    current = read(page, result)
    _verify_start(prior, current, result)
    if not current.queen_mode:
        tool(page, "Queen").click()
        current = read(page, result)
        _verify_start(prior, current, result)
        if not current.queen_mode:
            raise AgentError(Outcome.STATE_MISMATCH, "Queen tool did not activate")

    row, col = decode_action(action, board.size)
    position = (row, col)
    board.place_queen(row, col)
    expected = tuple(sorted((*current.queens, position)))
    expected_notes = tuple(note for note in current.notes if note != position)
    guarded_board = page.locator(
        f'main:has([aria-label="Placement tool"] button[aria-pressed="true"]:text-is("Queen")) '
        f'{BOARD}[data-puzzle-id="{current.puzzle_id}"]'
        f'[data-revision="{current.revision}"][aria-busy="false"]'
    )
    target = guarded_board.locator(
        f'[data-testid="cell-{row}-{col}"][data-row="{row}"][data-col="{col}"][data-queen="false"]'
    )
    timed_out = False
    verification_at = perf_counter()
    try:
        result.attempted_clicks += 1
        try:
            click_at = perf_counter()
            try:
                target.click()
            finally:
                verification_at = perf_counter()
                result.click_ms.append((verification_at - click_at) * 1000)
            actual = read(page, result, previous=current)
        except TimeoutError:
            result.timeouts += 1
            timed_out = True
            # A click may have succeeded before a response or actionability timeout.
            # Wait for at most one more idle observation, without a second click.
            actual = read(page, result)
        if board.is_solved() and actual.status == board.status and not actual.completion_dialog:
            require_same_puzzle(current, actual)
            page.get_by_role("dialog", name="Puzzle completed").wait_for()
            actual = read(page, result)
        require_same_puzzle(current, actual)
        result.unexpected_removals += len(set(current.queens) - set(actual.queens))
        if actual.revision == current.revision and actual.queens == current.queens:
            if timed_out:
                raise AgentError(Outcome.TIMEOUT, "No placement confirmed after timeout")
            result.invalid_actions += 1
            raise AgentError(Outcome.STATE_MISMATCH, actual.message or "Placement rejected")
        if (
            actual.revision != current.revision + 1
            or actual.queens != expected
            or actual.notes != expected_notes
            or actual.status != board.status
            or not actual.queen_mode
            or (actual.alert and not board.is_dead_end())
            or (board.is_solved() and not actual.completion_dialog)
        ):
            raise AgentError(
                Outcome.STATE_MISMATCH, "Rendered update differs from engine prediction"
            )
        result.confirmed_placements += 1
        result.recovered_timeouts += int(timed_out)
        return actual
    finally:
        result.verification_ms.append(elapsed_ms(verification_at))

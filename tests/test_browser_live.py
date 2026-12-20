"""Opt-in integration tests against the running loopback application."""

from dataclasses import replace
from pathlib import Path

import pytest
from playwright.sync_api import TimeoutError

from puzzle_pilot.automation import executor
from puzzle_pilot.automation.browser import BrowserOptions, isolated_page, launch, open_app, tool
from puzzle_pilot.automation.extractor import observe
from puzzle_pilot.automation.neural import MODES, Actors
from puzzle_pilot.automation.result import EpisodeResult, Outcome
from puzzle_pilot.automation.runner import run_episode
from puzzle_pilot.automation.solver import classical_solver
from puzzle_pilot.environment import GameStatus, decode_action
from puzzle_pilot.search import Status

pytestmark = pytest.mark.browser
PROFILE = Path(__file__).resolve().parents[1] / "configs" / "search" / "phase7h2.json"


@pytest.fixture(scope="module")
def desktop(request):
    if not request.config.getoption("--live-browser"):
        pytest.skip("Start the app and pass --live-browser")
    return BrowserOptions(
        url=request.config.getoption("--browser-url"),
        channel=request.config.getoption("--browser-channel"),
    )


@pytest.fixture(scope="module")
def browser(desktop):
    with launch(desktop) as instance:
        yield instance


@pytest.fixture
def page(browser, desktop):
    with isolated_page(browser, desktop) as instance:
        open_app(instance, desktop, 4, 42)
        yield instance


@pytest.fixture(scope="module")
def solver():
    return classical_solver(PROFILE)


def cell(page, row, col):
    return page.get_by_test_id(f"cell-{row}-{col}")


def act(page, row, col):
    before = observe(page)
    cell(page, row, col).click()
    return observe(page, previous=before)


def test_partial_notes_history_reset_and_completion(page, desktop, solver, tmp_path):
    empty = observe(page)
    plan = solver(empty.to_board()).actions
    first, second = (decode_action(action, 4) for action in plan[:2])
    partial = act(page, *first)
    page.get_by_test_id("undo").click()
    undone = observe(page, previous=partial)
    assert undone.queens == ()
    page.get_by_test_id("redo").click()
    redone = observe(page, previous=undone)
    assert redone.queens == (first,)
    tool(page, "Mark").click()
    cell(page, *second).click()
    assert observe(page).notes == (second,)

    result = run_episode(page, desktop, solver, EpisodeResult(4), tmp_path, "partial", fresh=False)
    assert result.outcome == Outcome.SOLVED, result.detail
    assert result.attempted_clicks == result.confirmed_placements == 3
    solved = observe(page)
    assert first in solved.queens and solved.notes == ()
    assert solved.completion_dialog and solved.to_board().is_solved()

    page.get_by_role("button", name="Close").click()
    already = run_episode(page, desktop, solver, EpisodeResult(4), tmp_path, "already", fresh=False)
    assert already.outcome == Outcome.ALREADY_SOLVED
    assert already.attempted_clicks == 0
    page.get_by_test_id("undo").click()
    unplaced = observe(page, previous=solved)
    # Reset clears every note, including ones hidden by a queen.
    page.get_by_test_id("reset").click()
    reset = observe(page, previous=unplaced)
    assert reset.puzzle_id == empty.puzzle_id and reset.regions == empty.regions
    assert reset.queens == reset.notes == ()


def test_size_new_puzzle_desktop_and_mobile(browser, desktop, solver, tmp_path):
    mobile = replace(desktop, width=390, height=844, mobile=True)
    with isolated_page(browser, mobile) as page:
        open_app(page, mobile, 4, 42)
        initial = observe(page)
        assert page.locator('[data-theme="light"]').count() == 1
        page.get_by_role("button", name="Switch to dark theme").click()
        assert page.locator('[data-theme="dark"]').count() == 1
        assert observe(page).regions == initial.regions
        page.get_by_test_id("size-selector").select_option("5")
        resized = observe(page, previous=initial, replacement=True)
        assert resized.size == 5 and resized.puzzle_id != initial.puzzle_id
        page.get_by_test_id("new-puzzle").click()
        fresh = observe(page, previous=resized, replacement=True)
        assert fresh.size == 5 and fresh.count == 0 and fresh.puzzle_id != resized.puzzle_id
        result = run_episode(
            page, mobile, solver, EpisodeResult(5), tmp_path, "mobile", fresh=False
        )
        assert result.outcome == Outcome.SOLVED, result.detail


def test_unsolvable_then_dead_end_preserve_existing_queens(page, desktop, solver, tmp_path):
    board = observe(page).to_board()
    for move in board.get_valid_moves():
        trial = board.copy()
        trial.place_queen(*move)
        if (
            trial.status == GameStatus.IN_PROGRESS
            and solver(trial).status == Status.PROVEN_UNSOLVABLE
        ):
            break
    else:
        pytest.fail("Fixture must contain a legal nonterminal move with no solution")
    partial = act(page, *move)
    result = run_episode(
        page, desktop, solver, EpisodeResult(4), tmp_path, "unsolvable", fresh=False
    )
    assert result.outcome == Outcome.UNSOLVABLE
    assert result.attempted_clicks == 0 and observe(page) == partial
    while trial.get_valid_moves():
        move = trial.get_valid_moves()[0]
        trial.place_queen(*move)
        dead = act(page, *move)
    assert dead.status == GameStatus.DEAD_END
    result = run_episode(page, desktop, solver, EpisodeResult(4), tmp_path, "dead", fresh=False)
    assert result.outcome == Outcome.DEAD_END
    assert result.attempted_clicks == 0 and observe(page) == dead


def test_replacement_with_same_layout_is_stale(page, desktop, solver, tmp_path):
    original = observe(page)

    def replace_during_planning(board):
        plan = solver(board)
        open_app(page, desktop, 4, 42)
        return plan

    result = run_episode(
        page,
        desktop,
        replace_during_planning,
        EpisodeResult(4),
        tmp_path,
        "stale",
        fresh=False,
        trace=True,
    )
    assert result.outcome == Outcome.STALE_PUZZLE
    assert result.attempted_clicks == 0 and result.state_mismatches == 1
    replacement = observe(page)
    assert replacement.puzzle_id != original.puzzle_id and replacement.regions == original.regions
    assert not replacement.queens
    assert {Path(path).suffix for path in result.artifacts} == {".png", ".zip"}


def test_unexpected_user_note_stops_execution(page, desktop, solver, tmp_path):
    def intervene(board):
        plan = solver(board)
        tool(page, "Mark").click()
        cell(page, 0, 0).click()
        return plan

    result = run_episode(
        page, desktop, intervene, EpisodeResult(4), tmp_path, "user-note", fresh=False
    )
    assert result.outcome == Outcome.STATE_MISMATCH and result.attempted_clicks == 0
    assert observe(page).notes == ((0, 0),)


@pytest.mark.parametrize("apply_late", [True, False], ids=["late-response", "request-aborted"])
def test_timeout_reobserves_without_repeating_toggle(
    page, desktop, solver, tmp_path, monkeypatch, apply_late
):
    # Hold only the first normal UI request. Release or abort it after a genuine
    # Playwright wait timeout. The agent itself never intercepts API actions.
    held = []
    requests = []

    def intercept(route):
        requests.append(route)
        if len(requests) == 1:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/puzzles/*/actions", intercept)

    def limited_observe(page, **kwargs):
        if not kwargs.get("previous") or len(requests) > 1:
            return observe(page, **kwargs)
        page.set_default_timeout(200)
        try:
            return observe(page, **kwargs)
        except TimeoutError:
            assert len(held) == 1
            if apply_late:
                held.pop().continue_()
            else:
                held.pop().abort()
            raise
        finally:
            page.set_default_timeout(desktop.timeout_ms)

    monkeypatch.setattr(executor, "observe", limited_observe)
    result = run_episode(page, desktop, solver, EpisodeResult(4), tmp_path, "delayed", fresh=False)
    assert result.timeouts == 1
    assert len(requests) == result.attempted_clicks
    if apply_late:
        assert result.outcome == Outcome.SOLVED, result.detail
        assert result.confirmed_placements == 4 and result.recovered_timeouts == 1
    else:
        assert result.outcome == Outcome.TIMEOUT
        assert result.attempted_clicks == 1 and result.confirmed_placements == 0
        assert observe(page).queens == ()


def test_browser_disconnection_is_structured(page, desktop, solver, tmp_path):
    def disconnect(board):
        plan = solver(board)
        page.close()
        return plan

    result = run_episode(
        page, desktop, disconnect, EpisodeResult(4), tmp_path, "closed", fresh=False
    )
    assert result.outcome == Outcome.DISCONNECTED and result.attempted_clicks == 0


@pytest.fixture(scope="module")
def actors(desktop):
    return Actors()


@pytest.mark.parametrize("mode", MODES)
def test_all_modes_use_real_guarded_clicks(page, desktop, actors, mode, tmp_path):
    initial = observe(page)
    solver = actors.solver(mode)
    result = run_episode(
        page, desktop, solver, EpisodeResult(4), tmp_path, mode, fresh=False, detailed=True
    )
    after = observe(page)
    assert result.outcome in (Outcome.SOLVED, Outcome.DEAD_END), result.detail
    assert after.puzzle_id == initial.puzzle_id
    assert after.revision == result.confirmed_placements == result.attempted_clicks > 0
    assert all(d["click_ms"] > 0 and d["verification_ms"] > 0 for d in result.decisions)
    assert after.status.value == result.decisions[-1]["status"]
    if mode.endswith("hybrid") or mode == "classical":
        assert result.completed and after.completion_dialog
        assert result.planning["status"] == Status.SOLVED
        if mode != "classical":
            assert result.planning["evaluations"] >= 4
            assert all(d["ranking"] for d in result.decisions)
    else:
        assert result.neural_calls == after.revision and not result.planning


def test_replaced_during_forward_pass(page, desktop, actors, tmp_path):
    solver = actors.solver("supervised-greedy")
    original = observe(page)
    hook = solver.actor.model.register_forward_hook(lambda *_: open_app(page, desktop, 4, 42))
    try:
        result = run_episode(
            page, desktop, solver, EpisodeResult(4), tmp_path, "stale-inference", fresh=False
        )
    finally:
        hook.remove()
    assert result.outcome == Outcome.STALE_PUZZLE
    assert result.neural_calls == result.state_mismatches == 1
    assert result.attempted_clicks == 0
    assert observe(page).puzzle_id != original.puzzle_id


def test_wrong_inventory_stops_before_inference(page, desktop, actors, tmp_path):
    result = run_episode(
        page,
        desktop,
        actors.solver("rl-greedy"),
        EpisodeResult(4),
        tmp_path,
        "wrong-layout",
        fresh=False,
        expected_layout={"fingerprint": "wrong"},
    )
    assert result.outcome == Outcome.STATE_MISMATCH
    assert result.attempted_clicks == result.neural_calls == 0


def test_hybrid_preserves_player_queen(page, desktop, actors, solver, tmp_path):
    first = decode_action(solver(observe(page).to_board()).actions[0], 4)
    act(page, *first)
    result = run_episode(
        page,
        desktop,
        actors.solver("rl-hybrid"),
        EpisodeResult(4),
        tmp_path,
        "partial-hybrid",
        fresh=False,
    )
    assert result.completed and result.confirmed_placements == 3
    assert first in observe(page).queens
    assert result.decisions[0]["depth"] == 1

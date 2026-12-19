"""Phase 8C portable actors, planning boundaries and matched accounting."""

import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import MagicMock
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from scripts import encode_browser_trace, run_browser_agent
from scripts.finish_browser_benchmark import category, comparisons, summarize

from puzzle_pilot.automation import runner
from puzzle_pilot.automation.browser import BrowserOptions
from puzzle_pilot.automation.neural import MODES, ROOT, Actors, NeuralSolver
from puzzle_pilot.automation.observation import Observation
from puzzle_pilot.automation.result import EpisodeResult, Outcome
from puzzle_pilot.automation.schedule import PAIRS, schedule
from puzzle_pilot.environment import GameStatus
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import greedy_inference
from puzzle_pilot.search import Limits, Policy, Status
from puzzle_pilot.search.policy import EXPORTS
from puzzle_pilot.solvers import BacktrackingSolver


@pytest.fixture(scope="module")
def actors():
    if any(not (ROOT / "artifacts" / folder).exists() for folder, _ in EXPORTS.values()):
        pytest.skip("Local portable exports unavailable")
    previous = torch.get_num_threads()
    try:
        yield Actors()
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize(("mode", "name"), [("supervised-greedy", "V2-D"), ("rl-greedy", "RL-P2")])
def test_frozen_actor_parity_and_mask(actors, corrected_board, mode, name):
    solver = actors.solver(mode)
    assert solver.actor is actors.load(name)
    model = solver.actor.model
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 301889
    before = model_fingerprint(model)
    reference = greedy_inference(model, corrected_board)
    for expected in reference["moves"]:
        action, ranking, timing = solver.decide(corrected_board, None)
        assert action == expected == ranking[0].action
        assert (
            sorted(c.action for c in ranking)
            == np.flatnonzero(corrected_board.get_action_mask()).tolist()
        )
        assert sum(c.probability for c in ranking) == pytest.approx(1)
        assert timing.inference_ms > 0
        corrected_board.place_queen(*divmod(action, 4))
    assert corrected_board.status.value == reference["status"]
    assert model_fingerprint(model) == before


class Tied(torch.nn.Module):
    def forward(self, features):
        assert torch.is_inference_mode_enabled()
        return torch.zeros_like(features[:, 0].flatten(1))


def test_ties_and_independent_sampling(actors, corrected_board):
    tied = Policy("fixture", Tied().eval())
    greedy = replace(actors.solver("rl-greedy"), actor=tied)
    corrected_board.place_queen(0, 1)
    assert greedy.decide(corrected_board, None)[0] == int(
        np.flatnonzero(corrected_board.get_action_mask())[0]
    )
    solver = actors.solver("rl-sampled", seed=57, temperature=2)
    a, b = np.random.default_rng(solver.seed), np.random.default_rng(57)
    for _ in range(8):
        action, ranking, _ = solver.decide(corrected_board, a)
        assert action == solver.decide(corrected_board, b)[0]
        weights = np.exp(np.array([c.logit for c in ranking]) / 2)
        assert [c.probability for c in ranking] == pytest.approx(weights / weights.sum())
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            actors.solver("rl-sampled", temperature=bad)
    with pytest.raises(ValueError):
        actors.solver("other")


def test_hybrid_extends_partial_board_and_honors_budget(actors, corrected_board):
    corrected_board.place_queen(0, 1)
    classical = actors.solver("classical")
    assert classical(corrected_board).model is None
    for mode in ("rl-hybrid", "supervised-hybrid"):
        solver = actors.solver(mode)
        timings = {}
        plan = solver.plan(corrected_board, timings)
        assert plan.status == Status.SOLVED and len(plan.actions) == 3
        assert plan.stats.evaluations == sum(t.inference_ms > 0 for t in timings.values())
        assert plan.model == solver.actor.name
        limited = replace(solver, config=replace(solver.config, limits=Limits(evaluations=0)))
        failure = limited.plan(corrected_board, {})
        assert failure.status == Status.BUDGET_EXHAUSTED
        assert failure.budget == "evaluations" and not failure.actions
        assert corrected_board.queen_count == 1


def test_live_dead_end_no_lookahead(corrected_board, monkeypatch, tmp_path):
    regions = tuple(map(tuple, corrected_board.regions.tolist()))
    initial = Observation(
        4, regions, (), (), GameStatus.IN_PROGRESS, "fixture", 0, 0, True, False, "", False
    )
    monkeypatch.setattr(runner, "read", lambda *args: initial)

    def forbidden(*args, **kwargs):
        pytest.fail("Live inference used a solver")

    monkeypatch.setattr(BacktrackingSolver, "__init__", forbidden)
    monkeypatch.setattr(runner, "validate_plan", forbidden)
    monkeypatch.setattr(NeuralSolver, "plan", forbidden)
    seen = []
    actor = Tied().eval()
    actor.register_forward_hook(lambda model, args, out: seen.append(args[0].clone()))
    solver = NeuralSolver("rl-greedy", Policy("ties", actor), None, None, 1)

    def fake_place(page, prior, board, action, result, delay):
        move = divmod(action, 4)
        board.place_queen(*move)
        result.confirmed_placements += 1
        result.attempted_clicks += 1
        return replace(
            prior,
            queens=prior.queens + (move,),
            revision=prior.revision + 1,
            count=prior.count + 1,
            status=board.status,
        )

    monkeypatch.setattr(runner, "place", fake_place)
    result = runner.run_episode(
        None,
        BrowserOptions(),
        solver,
        EpisodeResult(4),
        tmp_path,
        "dead",
        fresh=False,
        detailed=True,
    )
    assert result.outcome == Outcome.DEAD_END
    assert result.confirmed_placements == len(seen) == result.neural_calls == len(result.decisions)
    assert [int(x[0, 0].sum()) for x in seen] == list(range(len(seen)))
    row = json.loads(json.dumps(result.as_dict(), allow_nan=False))
    assert category(row) == "neural_dead_ends"
    assert row["decisions"][-1]["status"] == "DEAD_END"
    assert row["decisions"][0]["probability"] == pytest.approx(1 / 16)


def test_rotation_and_within_puzzle_aggregation():
    puzzles = [dict(fingerprint=str(i)) for i in range(8)]
    jobs = schedule(puzzles)
    assert len({job["episode_id"] for job in jobs}) == 64
    assert len({job["episode_id"].split("-", 1)[1] for job in jobs[::8]}) == 8
    rows = []
    for mode in MODES:
        trials = [j for j in jobs if j["mode"] == mode]
        assert {j["fingerprint"] for j in trials} == {str(i) for i in range(8)}
        for job in trials:
            rows.append(dict(**job, size=4, completed=job["sampling_seed"] in (None, 42)))
    design = dict(jobs=jobs, bootstrap=dict(seed=1, resamples=100, pairs=PAIRS))
    pairs, stats = comparisons(rows, design)
    assert all(pair["equal"] == 8 for pair in pairs.values())
    assert stats["rates"]["rl-sampled"]["samples"] == 8
    assert stats["rates"]["rl-sampled"]["estimate"] == pytest.approx(1 / 3)


def test_failure_accounting():
    rows = []
    for outcome in (Outcome.SOLVED, Outcome.DEAD_END, Outcome.SEARCH_LIMIT, Outcome.STALE_PUZZLE):
        result = EpisodeResult(4, outcome=outcome, total_ms=10 if outcome == Outcome.SOLVED else 2)
        if outcome == Outcome.DEAD_END:
            result.confirmed_placements = 2
        if outcome == Outcome.SEARCH_LIMIT:
            result.planning = {"status": "BUDGET_EXHAUSTED"}
        rows.append(
            result.as_dict() | dict(peak_process_mib=1, cuda_allocated_mib=None, wall_ms=12)
        )
    stats = summarize(rows)
    assert (
        stats["automation_failures"] == stats["neural_dead_ends"] == stats["budget_exhaustion"] == 1
    )
    assert stats["solve_percent"] == 25
    assert stats["all_attempts"]["total_ms"]["median"] == 2
    assert stats["successful"]["total_ms"]["median"] == 10


def test_benchmark_layout_check_precedes_planning(monkeypatch, corrected_board, tmp_path):
    regions = corrected_board.regions.tolist()
    obs = Observation(
        4,
        tuple(map(tuple, regions)),
        (),
        (),
        GameStatus.IN_PROGRESS,
        "session",
        0,
        0,
        True,
        False,
        "",
        False,
    )
    monkeypatch.setattr(runner, "read", lambda *args: obs)

    class Page:
        def screenshot(self, **kwargs):
            pass

    def forbidden(board):
        pytest.fail("Unexpected layout must never reach the planner")

    # A rotation shares a canonical fingerprint but changes action coordinates.
    result = runner.run_episode(
        Page(),
        BrowserOptions(),
        forbidden,
        EpisodeResult(4),
        tmp_path,
        "rotated",
        fresh=False,
        expected_layout={
            "fingerprint": runner.puzzle_fingerprint(regions),
            "regions": np.rot90(regions).tolist(),
        },
    )
    assert result.outcome == Outcome.STATE_MISMATCH and result.attempted_clicks == 0


def test_original_cli_defaults_to_classical_without_loading_an_actor(monkeypatch, tmp_path):
    class Browser:
        version = "fixture"

    class Page:
        video = None

    def no_model(*args):
        pytest.fail("Classical execution should not load model weights")

    def run(page, options, solver, result, output, label, **kwargs):
        assert options.headed and options.delay_ms == 350 and kwargs["screenshots"]
        assert callable(solver) and result.mode == "classical"
        result.total_ms = 1
        result.outcome = Outcome.SOLVED

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_browser_agent.py", "--size", "6", "--headed", "--delay-ms", "350", "--screenshot"],
    )
    monkeypatch.setattr(Actors, "load", no_model)
    monkeypatch.setattr(run_browser_agent, "ROOT", tmp_path)
    monkeypatch.setattr(run_browser_agent, "launch", lambda options: nullcontext(Browser()))
    monkeypatch.setattr(run_browser_agent, "isolated_page", lambda *args: nullcontext(Page()))
    monkeypatch.setattr(run_browser_agent, "run_episode", run)
    assert run_browser_agent.main() == 0
    report = json.loads(next(tmp_path.rglob("demo.json")).read_text(encoding="utf8"))
    assert report["size"] == 6 and report["model"] is None


def test_trace_video_uses_recorded_frames_and_elapsed_time(tmp_path, monkeypatch):
    trace = tmp_path / "trace.zip"
    with ZipFile(trace, "w") as archive:
        events = []
        for tick in (0, 80):
            name = f"{tick}.jpeg"
            events.append(
                json.dumps(dict(type="screencast-frame", file=name, pageId="demo", timestamp=tick))
            )
            archive.writestr(name, bytes([tick]))
        archive.writestr("trace.trace", "\n".join(events))
    process = MagicMock()
    process.wait.return_value = 0
    monkeypatch.setattr(
        encode_browser_trace.subprocess, "Popen", lambda *args, **kwargs: nullcontext(process)
    )
    assert encode_browser_trace.encode(trace, tmp_path / "output.webm", tmp_path / "ffmpeg") == 2
    frames = [c.args[0] for c in process.stdin.write.call_args_list]
    assert frames == [bytes([0])] * 2 + [bytes([80])] * 26

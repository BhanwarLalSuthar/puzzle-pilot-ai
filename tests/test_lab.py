"""Exercise session-bound recordings through FastAPI and the real portable actors."""

from concurrent.futures import ThreadPoolExecutor
from shutil import copytree
from threading import Event

import numpy as np
import pytest
import torch

from puzzle_pilot.api import app as api
from puzzle_pilot.api.lab import MAX_NODES, Lab
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ranked_actions
from puzzle_pilot.search import actors
from puzzle_pilot.search.actors import ROOT as PROJECT
from puzzle_pilot.search.policy import EXPORTS, Policy
from test_web_api import ROOT, change, create, move, request


@pytest.fixture
def studio(monkeypatch):
    if any(not (PROJECT / "artifacts" / folder).exists() for folder, _ in EXPORTS.values()):
        pytest.skip("Portable exports unavailable")
    threads = torch.get_num_threads()
    instance = Lab()
    monkeypatch.setattr(api, "lab", instance)
    yield instance
    torch.set_num_threads(threads)


def record(game, *modes, **params):
    result = change(game, "lab", size=game["size"], solvers=list(modes), **params)
    assert result.status_code == 200, result.text
    body = result.json()
    assert (body["id"], body["revision"]) == (game["id"], game["revision"])
    assert [t["mode"] for t in body["traces"]] == list(modes)
    return body["traces"]


def test_lazy_verified_models_and_parity(studio):
    catalog = request("/api/lab").json()
    assert len(catalog["solvers"]) == 6
    assert studio.actors is None
    game = move(create(), 0, 2)
    (classical,) = record(game, "classical")
    assert not studio.actors.policies and classical["inference_ms"] is None
    assert all(not f["ranking"] and f["candidates"] for f in classical["frames"])
    for mode, name in [("supervised-greedy", "V2-D"), ("rl-greedy", "RL-P2")]:
        (single,) = record(game, mode, single=True)
        assert len(single["frames"]) == 1
        if name == "V2-D":
            assert list(studio.actors.policies) == [name]
        policy = studio.actors.policies[name]
        assert not policy.model.training
        assert all(not p.requires_grad for p in policy.model.parameters())
        assert sum(p.numel() for p in policy.model.parameters()) == 301889
        assert catalog["models"][name]["manifest_sha256"] == EXPORTS[name][1]
        before = model_fingerprint(policy.model)
        (trace,) = record(game, mode)
        assert policy is studio.actors.policies[name]
        assert trace["actions"][:1] == single["actions"]
        board = PuzzleBoard(game["regions"])
        board.place_queen(0, 2)
        for i, frame in enumerate(trace["frames"]):
            assert frame["path"] == trace["actions"][:i]
            expected = ranked_actions(policy.model, board)
            assert frame["action"] == expected[0]["action"]
            assert [c["action"] for c in frame["ranking"]] == [c["action"] for c in expected]
            # Independent FP32 calls can differ in the last digits across worker threads.
            assert [c["probability"] for c in frame["ranking"]] == pytest.approx(
                [c["probability"] for c in expected], abs=1e-6
            )
            assert frame["inference_ms"] > 0
            board.place_queen(*divmod(frame["action"], game["size"]))
        assert trace["status"] == board.status.value
        assert model_fingerprint(policy.model) == before
    assert request(f"{ROOT}/{game['id']}").json() == game


def test_failure_and_search_event_replay(studio):
    game = request(ROOT, dict(size=8, seed=83000)).json()
    greedy, hybrid = record(game, "supervised-greedy", "supervised-hybrid")
    assert greedy["status"] == "DEAD_END" and len(greedy["actions"]) == 7
    assert hybrid["status"] == "SOLVED"
    assert hybrid["search"]["backtracks"] == 15
    board = PuzzleBoard(game["regions"])
    path = []
    returns = 0
    for event in hybrid["exploration"]:
        if event["kind"] == "backtrack":
            assert event["removed"] == path.pop()
            board.remove_queen(*divmod(event["removed"], 8))
            returns += 1
        assert path == event["path"]
        if event["kind"] == "place":
            assert (
                sorted(c["action"] for c in event["ranking"])
                == np.flatnonzero(board.get_action_mask()).tolist()
            )
            assert event["action"] in event["candidates"]
            path.append(event["action"])
            board.place_queen(*divmod(event["action"], 8))
    assert returns == hybrid["search"]["backtracks"]
    assert board.is_solved() and path == hybrid["actions"]
    assert [f["action"] for f in hybrid["frames"]] == path
    assert all(f in hybrid["exploration"] for f in hybrid["frames"])
    (limited,) = record(game, "rl-hybrid", nodes=1)
    assert limited["status"] == "BUDGET_EXHAUSTED" and not limited["actions"]
    assert limited["search"]["budget"] == "expanded"
    assert len(limited["exploration"]) == 1


def test_sampling_and_isolated_streams(studio):
    game = request(ROOT, dict(size=6, seed=83007)).json()
    settings = dict(seed=42, temperature=2)
    first, greedy = record(game, "rl-sampled", "rl-greedy", **settings)
    (second,) = record(game, "rl-sampled", **settings)
    assert first["actions"] == second["actions"]
    assert greedy["status"] == "DEAD_END"
    rng = np.random.default_rng(42)
    board = PuzzleBoard(game["regions"])
    for frame in first["frames"]:
        ranking = studio.actors.policies["RL-P2"].rank(board)
        logits = np.array([c.logit for c in ranking])
        p = np.exp((logits - logits.max()) / 2)
        p /= p.sum()
        assert [c["probability"] for c in frame["ranking"]] == pytest.approx(p, abs=1e-6)
        assert frame["action"] == ranking[rng.choice(len(ranking), p=p)].action
        board.place_queen(*divmod(frame["action"], 6))
    assert board.status.value == first["status"]


def test_stale_and_terminal(studio, monkeypatch):
    game = create()
    other = create()
    dead = move(move(move(game, 0, 0), 2, 1), 3, 3)
    assert change(game, "lab", size=4, solvers=["classical"]).status_code == 409
    assert change(other, "lab", size=5, solvers=["classical"]).status_code == 409
    (trace,) = record(dead, "rl-greedy")
    assert trace["status"] == "DEAD_END" and not trace["frames"] and trace["evaluations"] == 0
    assert request(f"{ROOT}/{other['id']}").json() == other

    def concurrent_edit(board, options):
        move(other, 0, 2)
        return []

    monkeypatch.setattr(studio, "record", concurrent_edit)
    assert change(other, "lab", size=4, solvers=["classical"]).status_code == 409


@pytest.mark.parametrize(
    "fields",
    [
        dict(solvers=[]),
        dict(solvers=["../model"]),
        dict(solvers=["classical"] * 2),
        dict(solvers=["classical", "rl-greedy", "rl-sampled"]),
        dict(nodes=0),
        dict(nodes=MAX_NODES + 1),
        dict(seed=1),
        dict(single=True),
        dict(size=9),
        dict(solvers=["rl-sampled"], seed=-1),
        dict(solvers=["rl-sampled"], temperature=0),
        dict(solvers=["rl-sampled"], temperature=6),
        dict(mask=[]),
        dict(weights="model.pt"),
    ],
)
def test_boundaries(fields):
    body = dict(size=4, solvers=["classical"]) | fields
    assert change(create(), "lab", **body).status_code == 422


def test_missing_and_corrupt_exports_preserve_play_and_classical(studio, monkeypatch, tmp_path):
    monkeypatch.setattr(actors, "ROOT", tmp_path)
    game = create()
    mode = {"size": 4, "solvers": ["supervised-greedy"]}
    folder, _ = EXPORTS["V2-D"]
    target = tmp_path / "artifacts" / folder
    for corrupt in (False, True):
        if corrupt:
            copytree(PROJECT / "artifacts" / folder, target)
            (target / "model.pt").write_bytes(b"invalid weights")
        error = change(game, "lab", **mode)
        assert error.status_code == 503
        assert f"artifacts/{folder}" in error.json()["detail"]
        assert str(tmp_path) not in error.text and not studio.actors.policies
        assert record(game, "classical")[0]["status"] == "SOLVED"
        assert request(f"{ROOT}/{game['id']}").json() == game
    assert move(game, 0, 2)["moves"] == 1


def test_overlapping_recordings_load_once_and_leave_play_responsive(studio, monkeypatch):
    real_load = Policy.load
    entered = Event()
    release = Event()
    other_started = Event()
    real_record = studio.record
    calls = []

    def load(name, *args):
        calls.append(name)
        entered.set()
        assert release.wait(10)
        return real_load(name, *args)

    def observed_record(board, options):
        if options.solvers == ["supervised-hybrid"]:
            other_started.set()
        return real_record(board, options)

    monkeypatch.setattr(Policy, "load", load)
    monkeypatch.setattr(studio, "record", observed_record)
    first, second, human = create(), create(), create()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(record, first, "supervised-greedy")
        try:
            assert entered.wait(5)
            b = pool.submit(record, second, "supervised-hybrid")
            assert other_started.wait(5)
            assert request("/api/health").status_code == 200
            assert move(human, 0, 2)["moves"] == 1
            assert not b.done()
        finally:
            release.set()
        assert a.result()[0]["status"] == "SOLVED"
        assert b.result()[0]["status"] == "SOLVED"
    assert calls == ["V2-D"]

"""Black-box requests against the local human-play API."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib import resources

import httpx
import pytest

from puzzle_pilot.api import app as api
from puzzle_pilot.api.game import EXCLUDED
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.generation import puzzle_fingerprint
from puzzle_pilot.solvers import BacktrackingSolver

ROOT = "/api/puzzles"
PUBLIC = {
    "id",
    "size",
    "regions",
    "queens",
    "status",
    "revision",
    "moves",
    "undos",
    "can_undo",
    "can_redo",
}


def request(path: str, payload: dict | None = None, **kwargs) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            if payload is None:
                return await client.get(path, **kwargs)
            return await client.post(path, json=payload, **kwargs)

    return asyncio.run(send())


def create(size: int = 4) -> dict:
    response = request(ROOT, {"size": size, "seed": 42})
    assert response.status_code == 201
    game = response.json()
    assert set(game) == PUBLIC
    return game


def change(game: dict, op: str = "actions", **fields) -> httpx.Response:
    return request(f"{ROOT}/{game['id']}/{op}", {"revision": game["revision"], **fields})


def move(game: dict, row: int, col: int) -> dict:
    result = change(game, row=row, col=col)
    assert result.status_code == 200
    updated = result.json()
    assert set(updated) == PUBLIC
    assert updated["revision"] == game["revision"] + 1
    return updated


@pytest.mark.parametrize("size", range(4, 9))
def test_creation_and_isolation(size):
    a, b = create(size), create(size)
    assert a["id"] != b["id"]
    assert a["regions"] == b["regions"]
    assert a["queens"] == [[False] * size] * size
    assert a["status"] == "IN_PROGRESS"
    board = PuzzleBoard(a["regions"])
    assert puzzle_fingerprint(board.regions) not in EXCLUDED
    assert BacktrackingSolver().count_with_stats(board, limit=2).count == 1
    move(a, 0, 0)
    assert request(f"{ROOT}/{b['id']}").json() == b


def test_benchmark_exclusions():
    contents = resources.files("puzzle_pilot.api").joinpath("excluded.txt").read_text("ascii")
    assert (
        sha256(contents.encode()).hexdigest()
        == "85a761b8b1a4ec8d98609ef0a7f20e581a02c98ad919bd094464f4d69ec3e483"
    )


@pytest.mark.parametrize(
    "row,col,reason", [(0, 2, "row"), (2, 0, "column"), (1, 1, "touch"), (1, 3, "region")]
)
def test_rejection_is_atomic(row, col, reason):
    game = move(create(), 0, 0)
    response = change(game, row=row, col=col)
    assert response.status_code == 422 and reason in response.json()["detail"]
    assert request(f"{ROOT}/{game['id']}").json() == game


def test_history_and_reset():
    start = create()
    assert change(start, "undo").status_code == 422
    placed = move(start, 0, 2)
    removed = move(placed, 0, 2)
    assert removed["queens"] == start["queens"]
    undone = change(removed, "undo").json()
    assert undone["can_redo"] and undone["queens"] == placed["queens"]
    redone = change(undone, "redo").json()
    assert redone["queens"] == removed["queens"]
    assert redone["moves"] == 2 and redone["undos"] == 1
    branch = move(change(redone, "undo").json(), 1, 0)
    assert not branch["can_redo"]
    assert change(branch, "reset").json() == {**start, "revision": branch["revision"] + 1}


def test_solved_and_dead_end():
    game = create()
    for row, col in [(0, 0), (2, 1), (3, 3)]:
        game = move(game, row, col)
    assert game["status"] == "DEAD_END"
    assert change(game, "undo").json()["status"] == "IN_PROGRESS"
    game = create()
    for row, col in enumerate([2, 0, 3, 1]):
        game = move(game, row, col)
    assert game["status"] == "SOLVED"
    assert move(game, 0, 2)["status"] == "IN_PROGRESS"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"size": 3},
        {"size": 9},
        {"size": "6"},
        {"size": True},
        {"size": 4, "seed": -1},
        {"size": 6, "solution": []},
    ],
)
def test_invalid_creation(body):
    assert request(ROOT, body).status_code == 422


def test_malformed_and_unknown():
    assert request("/api/health").json() == {"status": "ok"}
    assert request(ROOT + "/missing").status_code == 404
    game = create()
    for fields in [
        {"row": 0},
        {"row": 0, "col": 4},
        {"row": 0, "col": True},
        {"row": -1, "col": 0},
    ]:
        assert change(game, **fields).status_code == 422
    assert request(f"{ROOT}/{game['id']}/undo", {}).status_code == 422
    assert request(ROOT, {"size": 4}, headers={"Origin": "https://example.org"}).status_code == 403


def test_simultaneous_writes():
    game = create()
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda col: change(game, row=0, col=col), [0, 2]))
    assert sorted(r.status_code for r in responses) == [200, 409]
    assert request(f"{ROOT}/{game['id']}").json()["moves"] == 1
    for op in ("undo", "redo", "reset"):
        assert change(game, op).status_code == 409


def test_eviction_and_exhaustion(monkeypatch):
    monkeypatch.setattr(api, "CAPACITY", 1)
    monkeypatch.setattr(api, "sessions", api.OrderedDict())
    first = create()
    create()
    assert request(f"{ROOT}/{first['id']}").status_code == 404

    def fail(*args):
        raise RuntimeError("private diagnostics")

    monkeypatch.setattr(api, "generate_board", fail)
    response = request(ROOT, {"size": 5})
    assert response.status_code == 503 and "private" not in response.text


def test_idle_sessions_expire_by_last_access(monkeypatch):
    now = 10000.0
    monkeypatch.setattr(api, "monotonic", lambda: now)
    monkeypatch.setattr(api, "sessions", api.OrderedDict())
    idle, active = create(), create()
    now += api.SESSION_IDLE_SECONDS - 1
    assert request(f"{ROOT}/{active['id']}").status_code == 200
    now += 1
    create()
    assert idle["id"] not in api.sessions
    assert request(f"{ROOT}/{idle['id']}").status_code == 404
    assert request(f"{ROOT}/{active['id']}").status_code == 200


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e999"])
def test_nonfinite_rejection_is_json(value):
    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://localhost"
        ) as client:
            game = await client.post(ROOT, json={"size": 4, "seed": 42})
            lab_url = f"{ROOT}/{game.json()['id']}/lab"
            for path, body in (
                (ROOT, f'{{"size":4,"seed":{value}}}'),
                (
                    lab_url,
                    f'{{"size":4,"revision":0,"solvers":["rl-sampled"],"temperature":{value}}}',
                ),
            ):
                response = await client.post(
                    path, content=body, headers={"Content-Type": "application/json"}
                )
                assert response.status_code == 422
                assert response.json()["detail"]

    asyncio.run(send())


def test_unexpected_failure_has_a_safe_json_response(monkeypatch):
    def fail(*args):
        raise TypeError("private filesystem details")

    monkeypatch.setattr(api, "generate_board", fail)
    result = request(ROOT, {"size": 4})
    assert result.status_code == 500
    assert result.json() == {"detail": "Unexpected local API error."}
    assert result.headers["cache-control"] == "no-store"

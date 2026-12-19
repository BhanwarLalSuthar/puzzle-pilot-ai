"""Unit checks for the automation boundary without a browser or local services."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from puzzle_pilot.automation.browser import local_origin
from puzzle_pilot.automation.executor import require_same_puzzle
from puzzle_pilot.automation.observation import Observation
from puzzle_pilot.automation.result import AgentError, EpisodeResult, Outcome
from puzzle_pilot.automation.solver import validate_plan
from puzzle_pilot.environment import GameStatus, decode_action


@pytest.fixture
def raw_board(corrected_board) -> dict:
    return {
        "size": "4",
        "progress": "0 of 4",
        "id": "fixture-id_1",
        "revision": "0",
        "status": "IN_PROGRESS",
        "queenMode": "true",
        "completion": False,
        "message": "Place a queen.",
        "alert": False,
        "cells": [
            [f"cell-{row}-{col}", str(row), str(col), str(region * 7 + 10), "false", "false"]
            for row, line in reversed(list(enumerate(corrected_board.regions)))
            for col, region in reversed(list(enumerate(line)))
        ],
    }


def test_coordinate_mapping_and_region_relabeling(raw_board, corrected_board):
    observation = Observation.from_dom(raw_board)
    assert observation.to_board().regions.tolist() == corrected_board.regions.tolist()
    assert observation.regions[0][0] == 10
    assert decode_action(14, observation.size) == (3, 2)
    with pytest.raises(FrozenInstanceError):
        observation.size = 5


@pytest.mark.parametrize(
    ("index", "value"),
    [(1, "-1"), (2, "4"), (3, "bad"), (4, "yes"), (5, None), (0, "cell-1-1")],
)
def test_malformed_cell_attributes(raw_board, index, value):
    raw_board["cells"][0][index] = value
    with pytest.raises(ValueError):
        Observation.from_dom(raw_board)


def test_missing_duplicate_and_inconsistent_progress(raw_board):
    cell = raw_board["cells"].pop()
    with pytest.raises(ValueError, match="dimensions"):
        Observation.from_dom(raw_board)
    raw_board["cells"].append(raw_board["cells"][0].copy())
    with pytest.raises(ValueError, match="duplicate"):
        Observation.from_dom(raw_board)
    raw_board["cells"][-1] = cell
    raw_board["progress"] = "1 of 4"
    with pytest.raises(ValueError, match="Queen count"):
        Observation.from_dom(raw_board)


def test_engine_rejects_regions_placements_and_status(raw_board):
    obs = Observation.from_dom(raw_board)
    with pytest.raises(ValueError, match="distinct regions"):
        replace(obs, regions=((0, 0, 0, 0),) * 4).to_board()
    with pytest.raises(ValueError, match="connected"):
        replace(obs, regions=((0, 1, 2, 3), (1, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3))).to_board()
    with pytest.raises(ValueError, match="Cannot place"):
        replace(obs, queens=((0, 0), (0, 2))).to_board()
    with pytest.raises(ValueError, match="statuses"):
        replace(obs, status=GameStatus.SOLVED).to_board()


def test_private_replay_rejects_a_duplicate_or_incomplete_plan(corrected_board):
    corrected_board.place_queen(0, 1)
    validate_plan(corrected_board, (7, 8, 14))
    assert corrected_board.queen_count == 1
    for actions in ((1, 7, 8, 14), (7, 8), (16,)):
        with pytest.raises(ValueError):
            validate_plan(corrected_board, actions)


def test_stale_identity_even_on_identical_layout(raw_board):
    obs = Observation.from_dom(raw_board)
    with pytest.raises(AgentError) as exc:
        require_same_puzzle(obs, replace(obs, puzzle_id="other-session"))
    assert exc.value.outcome == Outcome.STALE_PUZZLE


@pytest.mark.parametrize("url", ["http://127.0.0.1:5173", "http://[::1]:5173", "http://localhost"])
def test_loopback_origins(url):
    assert local_origin(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost.example.org",
        "https://localhost",
        "http://127.0.0.1@outside.test",
        "http://other@127.0.0.1",
        "file:///localhost",
        "http://192.168.1.2",
        "http://127.0.0.1:65536",
        "http://127.0.0.1/api/puzzles",
        "http://localhost\\@evil.test",
    ],
)
def test_nonlocal_or_nonorigin_urls_fail(url):
    with pytest.raises(ValueError):
        local_origin(url)


def test_result_serializes_to_json():
    result = EpisodeResult(4, 42, Outcome.SOLVED, confirmed_placements=4)
    decoded = json.loads(json.dumps(result.as_dict()))
    assert decoded["outcome"] == "solved"
    assert decoded["completed"] and decoded["confirmed_placements"] == 4

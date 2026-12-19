"""Phase 7G checks use synthetic layouts and outcomes only."""

import numpy as np
import pytest

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.evaluation.independent_analysis import contrast, replay, summarize, verify_sampled
from puzzle_pilot.evaluation.independent_play import pick, stream
from puzzle_pilot.evaluation.independent_pool import quotas
from puzzle_pilot.evaluation.uncertainty import PuzzleBootstrap


def test_remainder_lexical():
    assert quotas(150, {"mutation": 35, "delay_30": 50, "delayed": 15}) == {
        "mutation": 52,
        "delay_30": 75,
        "delayed": 23,
    }


def test_stream_and_sampling_boundaries():
    assert stream("x", 1).random() == stream("x", 1).random() != stream("x", 2).random()
    p = np.array([0, 0.5, 0, 0.5, 0])
    assert [pick(p, x) for x in (0, 0.49, 0.5, 0.999)] == [1, 1, 3, 3]


def test_pairing_different_trial_counts():
    sizes = {"a": 4, "b": 5, "c": 5}
    one = {"a": [(1, 4)] * 20, "b": [(0, 3)] * 20, "c": [(0, 4)] * 20}
    other = {k: [(1, 4), (0, 3)] * 50 for k in sizes}
    d = contrast(PuzzleBootstrap(sizes, seed=5), one, other)
    assert d["estimate"] == pytest.approx(-1 / 6)
    assert d["primary_favored"] == 1 and d["comparison_favored"] == 2
    row = summarize("test", "sampled", "all", sizes, one)
    assert row["macro"] == 0.5 and row["rate"] == 1 / 3 and row["mc_se"] == 0


def test_first_wrong_and_archive_guard():
    regions = [[i] * 4 for i in range(4)]
    b = PuzzleBoard(regions)
    moves = []
    while (legal := np.flatnonzero(b.get_action_mask())).size:
        a = int(legal[0])
        p = np.zeros(16)
        p[legal] = 1 / len(legal)
        moves.append([a, p.tolist()])
        b.place_queen(*divmod(a, 4))
    row = dict(regions=regions, audit=dict(solution_action_ids=[1, 7, 8, 14]))
    error = replay(row, moves)["first_error"]
    assert (error["depth"], error["rank"], error["mass"]) == (0, 2, 0.25)
    moves[0][0] = 1
    with pytest.raises(ValueError, match="Invalid greedy"):
        replay(row, moves)


def test_sampled_replay_requires_legal_terminal_paths():
    regions = [[i] * 4 for i in range(4)]
    verify_sampled(regions, [[1, 7, 8, 14]])
    with pytest.raises(ValueError, match="Incomplete sampled"):
        verify_sampled(regions, [[1]])
    with pytest.raises(ValueError):
        verify_sampled(regions, [[1, 1]])

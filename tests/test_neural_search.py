"""Small independent oracles, controlled rankings and portable actor parity."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import greedy_inference
from puzzle_pilot.search import Limits, Policy, SearchConfig, Status, Strategy, search
from puzzle_pilot.solvers import BacktrackingSolver
from test_solution_counting import reference_count


class Scripted(torch.nn.Module):
    """Prefer a doomed corner, then the four moves of the corrected fixture."""

    def forward(self, features):
        assert torch.is_inference_mode_enabled() and not self.training
        scores = torch.zeros_like(features[:, 0].flatten(1))
        scores[:, [0, 1, 7, 8, 14]] = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
        return scores


MOCK = Policy("scripted", Scripted().eval())


@pytest.fixture
def corrected_board(original_layout):
    """Keep the unsolvable layout intact when requesting both fixtures together."""
    layout = [row.copy() for row in original_layout]
    layout[3][2] = 2
    return PuzzleBoard(layout)


def replay(board, result):
    current = board.copy()
    for action in result.actions:
        current.place_queen(*divmod(action, board.size))
    assert current.is_solved()
    assert np.all(current.queens[board.queens])


def test_order_cutoff_and_recovery(corrected_board):
    config = SearchConfig("top_k", k=2, trace=True)
    result = search(corrected_board, config, MOCK)
    assert result.status == Status.SOLVED
    assert result.actions == (1, 7, 8, 14)
    assert result.stats.backtracks > 0
    assert [e.path for e in result.trace if e.kind == "place" and len(e.path) == 1] == [(0,), (1,)]
    assert any(e.kind == "backtrack" and e.path == (0,) for e in result.trace)
    assert any(e.kind == "reject" and e.reason == "rank cutoff" for e in result.trace)
    assert result.trace[-1].kind == "solved"
    assert corrected_board.queen_count == 0
    replay(corrected_board, result)
    greedy = search(corrected_board, SearchConfig("greedy", trace=True), MOCK)
    one = search(corrected_board, replace(config, k=1), MOCK)
    assert greedy.status == one.status == Status.RESTRICTED_SEARCH_EXHAUSTED
    assert greedy.stats.backtracks == 0
    assert [e.path for e in greedy.trace if e.kind == "place"] == [
        e.path for e in one.trace if e.kind == "place"
    ]
    assert search(corrected_board, replace(config, k=3), MOCK).status == Status.SOLVED
    assert search(corrected_board, SearchConfig("hybrid", k=1), MOCK).status == (
        Status.RESTRICTED_SEARCH_EXHAUSTED
    )


@pytest.mark.parametrize("strategy", ["full", "hybrid", "classical"])
def test_complete_against_permutations(strategy, original_layout, corrected_board):
    solver = BacktrackingSolver()
    policy = None if strategy == "classical" else MOCK
    for layout in (
        original_layout,
        corrected_board.regions.tolist(),
        [[i] * 4 for i in range(4)],
        [list(range(5)) for _ in range(5)],
    ):
        for fixed in [(), *((cell,) for cell in PuzzleBoard(layout).get_valid_moves())]:
            count = reference_count(layout, fixed)
            board = PuzzleBoard(layout)
            for cell in fixed:
                board.place_queen(*cell)
            initial = board.queens
            exact = solver.solve(board)
            result = search(board, SearchConfig(strategy), policy)
            assert exact.found == bool(count)
            assert result.status == (Status.SOLVED if count else Status.PROVEN_UNSOLVABLE)
            np.testing.assert_array_equal(board.queens, initial)
            if count:
                replay(board, result)
            else:
                assert not result.actions
            if policy is None:
                assert result.stats.evaluations == result.stats.forward_calls == 0
                assert result.actions == tuple(a.action_id for a in exact.actions)
                assert result.stats.backtracks == exact.stats.backtracks
                assert result.stats.generated == exact.stats.placements_attempted
            assert not result.trace


@pytest.mark.parametrize("strategy", list(Strategy))
def test_terminals_and_prefills(strategy, original_layout, corrected_board):
    config = SearchConfig(strategy, k=2 if strategy == Strategy.TOP_K else None)
    policy = None if strategy == Strategy.CLASSICAL else MOCK
    dead = PuzzleBoard(original_layout)
    for board in (dead, corrected_board):
        for action in (1, 7, 8):
            board.place_queen(*divmod(action, 4))
    assert dead.is_dead_end() and MOCK.rank(dead) == ()
    failure = search(dead, config, policy)
    assert failure.status == (
        Status.RESTRICTED_SEARCH_EXHAUSTED if config.restricted else Status.PROVEN_UNSOLVABLE
    )
    assert failure.stats.evaluations == 0
    partial = search(corrected_board, config, policy)
    assert partial.actions == (14,)
    assert corrected_board.queen_count == 3
    replay(corrected_board, partial)
    corrected_board.place_queen(3, 2)
    solved = search(corrected_board, config, policy)
    assert solved.status == Status.SOLVED and solved.actions == ()
    assert solved.stats.expanded == solved.stats.generated == 0


def test_transpositions_cache_and_isolation(original_layout, corrected_board):
    board = PuzzleBoard(original_layout)
    config = SearchConfig("full", cache=True, trace=True)
    result = search(board, config, MOCK)
    assert result.status == Status.PROVEN_UNSOLVABLE
    assert result.stats.duplicates > 0 and any(e.kind == "duplicate" for e in result.trace)
    assert result.stats.expanded == result.stats.unique_states
    assert result.stats.evaluations == result.stats.unique_evaluations
    assert result.stats.cache_hits == 0
    no_table = replace(config, limits=Limits(table_capacity=0))
    cached = search(board, no_table, MOCK)
    uncached = search(board, replace(no_table, cache=False), MOCK)
    assert cached.trace == uncached.trace
    assert cached.status == uncached.status == result.status
    assert cached.stats.cache_hits > 0 and not cached.stats.duplicates
    assert cached.stats.cache_lookups == cached.stats.cache_hits + cached.stats.cache_misses
    assert cached.stats.evaluations < uncached.stats.evaluations
    assert cached.stats.evaluations == uncached.stats.unique_evaluations
    assert search(corrected_board, config, MOCK).status == Status.SOLVED
    assert search(board, replace(config, limits=Limits(table_capacity=2)), MOCK).status == (
        Status.PROVEN_UNSOLVABLE
    )


class BeamScores(torch.nn.Module):
    def forward(self, features):
        scores = torch.full_like(features[:, 0].flatten(1), -1000.0)
        for row, occupied in zip(scores, features[:, 0].flatten(1), strict=True):
            if not occupied.any():
                row[1], row[7] = 0.0, -0.1
            elif occupied.sum() == 1 and occupied[7]:
                row[1] = 0.0
            elif occupied.sum() >= 2:
                row[8], row[14] = 1.0, 0.0
            # After action 1, ties dilute the probability of action 7.
        return scores


@pytest.mark.parametrize("width", [2, 4, 8])
def test_beam_best_equivalent_path_and_zero_mass(width, corrected_board):
    policy = Policy("beam", BeamScores().eval())
    config = SearchConfig("beam", width=width, trace=True)
    assert policy.rank(corrected_board)[-1].probability == 0
    result = search(corrected_board, config, policy)
    replay(corrected_board, result)
    assert result.actions[:2] == (7, 1)
    assert any(e.kind == "duplicate" and e.path == (1, 7) for e in result.trace)
    assert result.stats.duplicates > 0
    assert result.stats.forward_calls < result.stats.evaluations
    assert result.stats.max_frontier <= width
    assert result.stats.unique_evaluations == result.stats.evaluations
    assert search(corrected_board, config, policy).trace == result.trace


def test_rank_mask_ties_and_reused_features(corrected_board):
    corrected_board.place_queen(0, 1)
    mask = corrected_board.get_action_mask()
    obs = encode_state(corrected_board)
    ranking = MOCK.rank(corrected_board, obs, mask)
    assert ranking == MOCK.rank(corrected_board)
    assert sorted(c.action for c in ranking) == np.flatnonzero(mask).tolist()
    assert sum(c.probability for c in ranking) == pytest.approx(1)
    tied = [c.action for c in MOCK.rank(PuzzleBoard([[r] * 4 for r in range(4)])) if c.logit == 0]
    assert len(tied) > 1 and tied == sorted(tied)
    with pytest.raises(ValueError):
        MOCK.rank(corrected_board, obs, ~mask)
    corrected_board.place_queen(1, 3)
    with pytest.raises(ValueError):
        MOCK.rank(corrected_board, obs)


@pytest.mark.parametrize("name", ["expanded", "generated", "evaluations", "backtracks", "seconds"])
def test_budget_abort_and_retry(name, corrected_board):
    limit = 0 if name in ("seconds", "backtracks") else 1
    config = SearchConfig("full", trace=True, limits=Limits(**{name: limit}))
    result = search(corrected_board, config, MOCK)
    assert result.status == Status.BUDGET_EXHAUSTED and result.budget == name
    assert result.actions == () and result.trace[-1].kind == "budget"
    if name != "seconds":
        assert getattr(result.stats, name) == limit
    assert corrected_board.queen_count == 0
    replay(corrected_board, search(corrected_board, replace(config, limits=Limits()), MOCK))


def test_batch_budget_and_classical_limit(corrected_board):
    config = SearchConfig("beam", limits=Limits(evaluations=2))
    result = search(corrected_board, config, MOCK)
    assert result.budget == "evaluations" and result.stats.evaluations == 1
    classical = SearchConfig("classical", limits=Limits(generated=0))
    assert search(corrected_board, classical).budget == "generated"
    for kwargs in (dict(strategy="top_k"), dict(strategy="full", k=2), dict(width=0)):
        with pytest.raises(ValueError):
            SearchConfig(**kwargs)
    for value in (-1, 1.2, True):
        with pytest.raises(ValueError):
            Limits(expanded=value)
    with pytest.raises(ValueError):
        Limits(seconds=float("nan"))


def test_reject_substituted_manifest(tmp_path):
    folder = tmp_path / "puzzlepilot_rl_p2"
    folder.mkdir()
    (folder / "checksums.json").write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        Policy.load("RL-P2", root=tmp_path)


@pytest.mark.parametrize("name", ["V2-D", "RL-P2"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_portable_parity_and_integrity(name, device, corrected_board, original_layout):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if not Path(
        "artifacts", "puzzlepilot_v2_d" if name == "V2-D" else "puzzlepilot_rl_p2"
    ).exists():
        pytest.skip("Local portable export unavailable")
    policy = Policy.load(name, device)
    assert not policy.model.training and all(not p.requires_grad for p in policy.model.parameters())
    before = model_fingerprint(policy.model)
    partial = corrected_board.copy()
    partial.place_queen(2, 0)
    for board in (corrected_board, partial, PuzzleBoard(original_layout)):
        expected = greedy_inference(policy.model, board)
        result = search(board, SearchConfig("greedy", trace=True), policy)
        assert [e.path[-1] for e in result.trace if e.kind == "place"] == expected["moves"]
        assert (result.status == Status.SOLVED) == (expected["status"] == "SOLVED")
        ranking = policy.rank(board)
        assert [c.action for c in ranking] == [c["action"] for c in expected["ranked_actions"]]
        assert [c.probability for c in ranking] == pytest.approx(
            [c["probability"] for c in expected["ranked_actions"]]
        )
    replay(corrected_board, search(corrected_board, SearchConfig("beam"), policy))
    if device == "cuda":
        cudnn = torch.backends.cudnn
        for tf32 in (False, True):
            with cudnn.flags(enabled=True, deterministic=True, allow_tf32=tf32):
                expected = greedy_inference(policy.model, corrected_board)["ranked_actions"]
                ranking = policy.rank(corrected_board)
                assert cudnn.allow_tf32 == tf32
                assert [c.probability for c in ranking] == [c["probability"] for c in expected]
    assert model_fingerprint(policy.model) == before
    del policy
    if device == "cuda":
        torch.cuda.empty_cache()

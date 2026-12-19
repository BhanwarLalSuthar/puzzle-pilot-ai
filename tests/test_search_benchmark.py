"""Phase 7H.2 accounting and frozen-selection regressions."""

import csv
from pathlib import Path

import pytest

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.search_benchmark import (
    LIMITS,
    configurations,
    fallback,
    measure,
    paired,
    select,
    summarize,
    verify_solution,
)
from puzzle_pilot.evaluation.search_benchmark_report import verify_report_rows
from puzzle_pilot.evaluation.search_pool import verify_pool
from puzzle_pilot.generation.canonical import puzzle_fingerprint
from puzzle_pilot.search import Limits, Policy, SearchConfig, Status, search
from puzzle_pilot.search.policy import EXPORTS
from test_neural_search import MOCK


@pytest.fixture
def board():
    return PuzzleBoard([[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 2, 1]])


def test_counts_and_replay(board):
    spec = configurations()["classical"]
    row, trace = measure(board, spec, {})
    assert row["status"] == Status.SOLVED and row["verified"]
    assert verify_solution(board, row["actions"]) and not verify_solution(board, ())
    assert row["unique_states"] == row["generated"] + 1
    assert row["ranking_ms"] == row["forward_calls"] == 0
    assert trace == () and board.queen_count == 0
    limited, _ = measure(board, spec, {}, seconds=0)
    assert limited["status"] == Status.BUDGET_EXHAUSTED
    assert limited["budget"] == "seconds" and not limited["verified"]
    result = summarize([r | {"size": 4} for r in (row, limited)])
    assert result["attempted"] == 2 and result["solve_rate"] == result["macro_solve_rate"] == 0.5
    assert result["successful_latency"]["median_ms"] == row["latency_ms"]


def test_fallback_counts_only_classical_recovery(board):
    policies = {"scripted": MOCK}
    greedy = {"model": "scripted", "strategy": "greedy"}
    result = fallback(board, greedy, policies)
    assert result["verified"] and result["fallback_invoked"] and result["fallback_recovered"]
    assert not result["neural_solved"]
    assert result["neural_status"] == Status.RESTRICTED_SEARCH_EXHAUSTED
    top = dict(greedy, strategy="top_k", k=2)
    result = fallback(board, top, policies)
    assert result["verified"] and result["neural_solved"]
    assert not result["fallback_invoked"] and not result["fallback_recovered"]
    assert board.queen_count == 0


def test_selection_eligibility_score_and_ties():
    configs = configurations()

    def metrics(solved, p95, invalid=0):
        return dict(
            solved=solved,
            solve_rate=solved / 500,
            invalid=invalid,
            status={},
            latency=dict(p95_ms=p95, median_ms=3),
        )

    data = {name: metrics(480, 5) for name in configs}
    data["V2-D top-3"] = metrics(498, 6)
    data["RL-P2 top-3"] = metrics(498, 6)
    data["V2-D hybrid"] = metrics(500, 20)
    data["RL-P2 hybrid"] = metrics(500, 2, invalid=1)
    data["classical"] = metrics(498, 3)
    choice = select(data, configs)
    assert choice["A"] == dict(strategy="RL-P2 greedy", meets_targets=False)
    assert choice["B"] == dict(strategy="RL-P2 top-3", meets_targets=True)
    assert choice["C"]["strategy"] == choice["D"]["strategy"] == "V2-D hybrid"


def test_paired_comparisons_align_by_identity():
    rows = [
        dict(
            size=4 + i % 2,
            puzzle=str(i),
            verified=True,
            latency_ms=float(i),
            expanded=i,
            backtracks=0,
            ranking_ms=0.0,
        )
        for i in range(10)
    ]
    faster = [r | {"latency_ms": r["latency_ms"] - 1} for r in reversed(rows)]
    result = paired({"a": rows, "b": faster}, [("a", "b")], seed=7, resamples=20)
    assert result["a minus b"]["latency_ms"]["ci95"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="matched"):
        paired({"a": rows, "b": faster[:-1]}, [("a", "b")], seed=7, resamples=20)


def test_canonical_exclusion_and_quotas(board):
    key = puzzle_fingerprint(board.regions)
    layouts = {key: board.regions.tolist()}
    assert list(verify_pool(layouts, set(), {4: 1})) == [key]
    with pytest.raises(ValueError, match="isolation"):
        verify_pool(layouts, {key})
    with pytest.raises(ValueError, match="quota"):
        verify_pool(layouts, set(), {4: 2})


def test_report_reconciles_csv(tmp_path, board):
    row, _ = measure(board, configurations()["classical"], {})
    row |= dict(size=4, puzzle="test", mode="cpu", strategy="classical")
    path = tmp_path / "results.csv"
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, row.keys())
        writer.writeheader()
        writer.writerow(row)
    summary = {"cpu": {"classical": summarize([row])}}
    verify_report_rows(path, summary)
    summary["cpu"]["classical"]["solved"] = 0
    with pytest.raises(ValueError, match="counts"):
        verify_report_rows(path, summary)


def test_search_keeps_portable_checkpoint_and_resident_tensors(board):
    path = Path("artifacts/puzzlepilot_v2_d/model.pt")
    if not path.exists():
        pytest.skip("local portable export unavailable")
    digest = sha256_file(path)
    policy = Policy.load("V2-D")
    tensors = model_fingerprint(policy.model)
    row, _ = measure(board, configurations()["V2-D hybrid"], {"V2-D": policy})
    assert row["verified"]
    assert model_fingerprint(policy.model) == tensors
    assert sha256_file(path) == digest


def test_deployment_profile_runs_classical_search(board):
    profile = read_json(Path("configs/search/phase7h2.json"))
    limits = Limits(**profile["limits"])
    assert limits.expanded == LIMITS.expanded and limits.seconds == 2
    config = SearchConfig(**profile["default_solver"], limits=limits)
    result = search(board, config)
    assert result.model is None and result.status == Status.SOLVED
    assert verify_solution(board, result.actions)
    assert profile["models"]["V2-D"]["checksums_sha256"] == EXPORTS["V2-D"][1]

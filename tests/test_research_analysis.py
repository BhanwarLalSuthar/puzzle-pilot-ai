"""Check paired, fixed-seed uncertainty and candidate/report consistency."""

from copy import deepcopy

import pytest

from puzzle_pilot.training.fine_tuning_source import identity_digest
from puzzle_pilot.training.fine_tuning_validation import first_error_ranking
from puzzle_pilot.training.research_analysis import choose_candidate, paired_seed_interval
from puzzle_pilot.training.research_report import check_evidence


def test_paired_bootstrap_resamples_five_puzzles_with_all_seeds():
    keys = [str(i) for i in range(5)]
    solved = {key: {"size": 7, "status": "SOLVED"} for key in keys}
    failed = {key: {"size": 7, "status": "DEAD_END"} for key in reversed(keys)}
    left, right = {42: solved, 43: failed, 44: solved}, dict.fromkeys((42, 43, 44), failed)
    result = paired_seed_interval(left, right, seed=42, resamples=200)
    assert result == paired_seed_interval(left, right, seed=42, resamples=200)
    assert result["paired_puzzle_count"] == 5 and result["samples"] == 5
    assert result["estimate"] == pytest.approx(2 / 3)
    assert result["ci95"] == pytest.approx([2 / 3, 2 / 3])
    assert result["sample_sd_across_seed_differences"] > 0
    with pytest.raises(ValueError, match="identical training seeds"):
        paired_seed_interval(left, {42: failed}, seed=42, resamples=200)
    with pytest.raises(ValueError, match="identical puzzle"):
        paired_seed_interval(left, right | {42: {}}, seed=42, resamples=200)


def test_first_error_ranking_uses_legal_logits_and_row_major_ties():
    result = first_error_ranking([(6, 2.0), (2, 1.0), (1, 1.0)], {1, 2}, 6)
    assert result["best_correct_rank"] == 2
    assert [a["action"] for a in result["correct_alternatives"]] == [1, 2]
    assert result["best_correct_logit_gap"] == 1.0
    assert result["selected_probability"] > 0.5


def test_candidate_uses_mean_then_kl_and_keeps_representative_seed():
    def run(seed, count, kl):
        final = {
            "rollout": {"solved": count, "puzzles": 5},
            "states": {"all": {"kl_divergence": kl}},
        }
        return {"final": final, "checkpoint": {"seed": seed}, "history": [{"validation": final}]}

    names = (42, 43, 44)
    a = {str(s): run(s, n, 0.2) for s, n in zip(names, (4, 2, 3), strict=True)}
    b = {str(s): run(s, n, 0.1) for s, n in zip(names, (2, 3, 4), strict=True)}
    choice, representative = choose_candidate({"a": a, "b": b}, 42)
    assert choice == "b"
    assert representative["checkpoint"]["seed"] == 42
    protocol = {"selection": {"representative_seed": 42}}
    candidate = {"condition": "b", "checkpoint": representative["checkpoint"]}
    runs = {"a": a, "b": b}
    results = {
        "runs": runs,
        "protocol_sha256": identity_digest(protocol),
        "candidate": candidate,
        "conditions": {c: {"mean_solve_rate": 0.6} for c in runs},
    }
    outcomes = {
        c: {
            s: {
                str(i): {
                    "status": "SOLVED" if i < entry["final"]["rollout"]["solved"] else "DEAD_END"
                }
                for i in range(5)
            }
            for s, entry in rows.items()
        }
        for c, rows in runs.items()
    }
    check_evidence(protocol, results, outcomes, candidate)
    altered = deepcopy(results)
    altered["conditions"]["b"]["mean_solve_rate"] = 0.8
    with pytest.raises(ValueError, match="solve mean"):
        check_evidence(protocol, altered, outcomes, candidate)

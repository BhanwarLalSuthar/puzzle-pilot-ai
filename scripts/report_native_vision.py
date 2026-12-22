"""Summarize saved observations without rerunning recognition on consumed groups."""

import json
from collections import Counter

import numpy as np
import torch

from browser_fixtures import reference
from capture_browser_vision import excluded
from export_browser_models import identity
from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.generation import puzzle_fingerprint
from verify_browser_vision import OUT, digest, read, save


def latency(values: list[float]) -> dict:
    median, p95 = np.percentile(values, [50, 95])
    return dict(count=len(values), median_ms=float(median), p95_ms=float(p95))


@torch.inference_mode()
def check_demo(profile: dict) -> dict:
    torch.set_num_threads(1)
    row = next(
        r for r in read(OUT / "development_manifest.json") if r["path"] == profile["fixture"]
    )
    board = PuzzleBoard(row["regions"])
    for r, c in np.argwhere(row["queens"]).tolist():
        board.place_queen(r, c)
    features = torch.from_numpy(encode_state(board)[None])
    mask = torch.from_numpy(board.get_action_mask().reshape(1, -1)).bool()
    report = {}
    for actor, pred in profile["predictions"].items():
        model, metadata = identity(actor)
        expected = reference(model(features), mask)
        assert pred["features"] == features.flatten().tolist()
        assert pred["mask"] == mask.flatten().tolist()
        assert pred["top"] == expected["top"]
        error = float(np.max(np.abs(np.subtract(pred["logits"], expected["logits"]))))
        assert error <= 1e-4
        report[actor] = dict(
            metadata=metadata,
            features=len(pred["features"]),
            mask=len(pred["mask"]),
            top=pred["top"],
            probability=pred["selectedProbability"],
            max_logit_error=error,
        )
    return report


def main():
    manifest = read(OUT / "manifest.json")
    capture = read(OUT / "capture.json")
    assert digest(OUT / "manifest.json") == capture["manifest"]
    assert digest(OUT / "protocol.json") == capture["protocol"]
    positive = [r for r in manifest if r["positive"]]
    ids = Counter(r["fingerprint"] for r in positive)
    neg_ids = [r["fingerprint"] for r in manifest if not r["positive"] and r["fingerprint"]]
    assert len(ids) == 50 and set(ids.values()) == {4}
    assert len(set(neg_ids)) == len(neg_ids) == 32 and not ids.keys() & set(neg_ids)
    assert not (set(neg_ids) | ids.keys()) & excluded()
    assert all(puzzle_fingerprint(np.array(r["regions"])) == r["fingerprint"] for r in positive)
    evidence = read(OUT / "evaluation_offline.json")
    profile = read(OUT / "offline_verification.json")
    metrics = read(OUT / "evaluation_metrics.json")
    assert not any(e[k] for e in (evidence, profile) for k in ("errors", "unexpected"))
    for result in metrics["predictions"].values():
        assert all(
            result[k] == result["count"] for k in ("features", "mask", "status", "top", "action")
        )
        assert result["logits"] <= 1e-4 and result["probabilities"] <= 1e-5
    times = []
    records = map(json.loads, (OUT / "evaluation.jsonl").read_text().splitlines())
    for row, record in zip(manifest, records, strict=True):
        assert row["path"] == record["path"]
        if row["positive"] and record["prediction"]:
            times.append(record["observation"]["timing"])
    save(
        "performance.json",
        dict(
            protocol_sha256=capture["protocol"],
            browser=evidence["chrome"],
            page_worker_ms=evidence["page_worker_ms"],
            initialization=evidence["cold"],
            stages=read(OUT / "evaluation_timings.json"),
            image_to_prediction=latency([x["total"] for x in times]),
            page_round_trip=latency([x["roundTrip"] for x in times]),
            repeated=profile["repeated"],
            released=profile["released"],
            demo=check_demo(profile),
            renderers="Aggregate renderer working sets by PID in bytes, including shared pages.",
            capacity="WASM capacity is linear addressable bytes. Heap samples cover the page.",
        ),
    )


if __name__ == "__main__":
    main()

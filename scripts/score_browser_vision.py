"""Independent DOM, Python vision and FP32 comparisons on recorded Chrome results."""

import argparse
import csv
import json
import math
from collections import Counter

import cv2
import numpy as np
import torch

from browser_fixtures import reference
from export_browser_models import identity
from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.vision.recognition import Outcome, recognize
from puzzle_pilot.vision.solution.image_io import decode_image
from verify_browser_vision import ACTORS, OUT, ROOT, development, digest, read, save


def normalize(regions):
    ids = {}
    return [[ids.setdefault(x, len(ids)) for x in row] for row in regions]


def exact(row, regions, queens, notes) -> bool:
    return (
        row["positive"]
        and normalize(regions) == normalize(row["regions"])
        and np.array_equal(queens, row["queens"])
        and np.array_equal(notes, row["notes"])
    )


def score(row, record, models):
    path = ROOT / record["path"]
    assert row["path"] == record["path"] and row["sha256"] == digest(path)
    obs = record["observation"]
    py = recognize(decode_image(path.read_bytes()))
    python = py.status == Outcome.RECOGNIZED
    accepted = obs["status"] == "RECOGNIZED"
    positive = row["positive"]
    result = dict(
        path=row["path"],
        source=row.get("source", "10d"),
        state=row["state"],
        size=row.get("size"),
        positive=positive,
        python=python,
        python_correct=python and exact(row, py.regions, py.queens, py.notes),
        python_reason=py.reason,
        accepted=accepted,
        reason=obs.get("reason", ""),
        correct=accepted and exact(row, obs["regions"], obs["queens"], obs["notes"]),
        actor=record["actor"],
        **{k + "_ms": v for k, v in obs["timing"].items()},
    )
    if not (positive and accepted):
        assert accepted == (record.get("prediction") is not None)
        return result
    grid = obs["grid"]
    n = row["size"]
    result.update(
        grid=n == grid["size"],
        regions=normalize(obs["regions"]) == normalize(row["regions"]),
        queens=row["queens"] == obs["queens"],
        notes=row["notes"] == obs["notes"],
        cells=n * n,
        safe=0,
    )
    if result["grid"]:
        errors = []
        for c, (left, t, r, b) in zip(grid["cells"], row["boards"][0]["cells"], strict=True):
            x, y = c["x"], c["y"]
            result["safe"] += int(
                left + 0.1 * (r - left) < x < r - 0.1 * (r - left)
                and t + 0.1 * (b - t) < y < b - 0.1 * (b - t)
            )
            errors.append(math.hypot(x - (left + r) / 2, y - (t + b) / 2))
        result["max_error"] = max(errors)
    if not result["correct"]:
        return result
    board = PuzzleBoard(row["regions"])
    for r, c in np.argwhere(row["queens"]).tolist():
        board.place_queen(r, c)
    features = torch.from_numpy(encode_state(board)[None])
    mask = torch.from_numpy(board.get_action_mask().reshape(1, -1)).bool()
    actor = models[record["actor"]]
    expected = reference(actor(features), mask)
    pred = record["prediction"]
    result.update(
        features=pred["features"] == features.flatten().tolist(),
        mask=pred["mask"] == mask.flatten().tolist(),
        status=pred["status"] == row["status"],
        top=pred["top"] == expected["top"],
        action=pred["greedy"] == expected["greedy"],
        **{k + "_ms": v for k, v in pred["timing"].items()},
    )
    for key in ("logits", "probabilities"):
        result[key] = float(np.max(np.abs(np.subtract(pred[key], expected[key]))))
    return result


def summarize(rows):
    positive = [x for x in rows if x["positive"]]
    neg = [x for x in rows if not x["positive"]]
    return dict(
        positives=len(positive),
        negatives=len(neg),
        python_accepted=sum(x["python"] for x in positive),
        python_correct=sum(x["python_correct"] for x in rows),
        python_false_accept=sum(x["python"] for x in neg),
        browser_accepted=sum(x["accepted"] for x in positive),
        browser_correct=sum(x["correct"] for x in rows),
        browser_incorrect=sum(x["accepted"] and not x["correct"] for x in positive),
        browser_false_accept=sum(x["accepted"] for x in neg),
        python_only=sum(x["python"] and not x["accepted"] for x in rows),
        browser_only=sum(x["accepted"] and not x["python"] for x in rows),
        both_rejected=sum(not x["accepted"] and not x["python"] for x in rows),
        rejections=Counter(x["reason"] for x in positive if not x["accepted"]),
        negative_reasons=Counter(x["reason"] for x in neg),
        max_center_error=max((x.get("max_error", 0) for x in positive), default=None),
        **{
            k: sum(x.get(k, 0) for x in positive)
            for k in ("grid", "regions", "queens", "notes", "cells", "safe")
        },
        predictions={
            a: prediction_stats([x for x in positive if x["actor"] == a and x["correct"]])
            for a in ACTORS
        },
    )


def prediction_stats(rows):
    return dict(
        count=len(rows),
        **{k: sum(x[k] for x in rows) for k in ("features", "mask", "status", "top", "action")},
        **{k: max((x[k] for x in rows), default=None) for k in ("logits", "probabilities")},
    )


def distribution(samples):
    return dict(
        count=len(samples), median=float(np.median(samples)), p95=float(np.percentile(samples, 95))
    )


@torch.inference_mode()
def main(mode: str):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    dev = mode == "development"
    rows = development() if dev else read(OUT / "manifest.json")
    models = {a: identity(a)[0] for a in ACTORS}
    records = map(json.loads, (OUT / (mode + ".jsonl")).read_text().splitlines())
    scored = [score(row, record, models) for row, record in zip(rows, records, strict=True)]
    with (OUT / ("development.csv" if dev else "per_image_results.csv")).open(
        "w", newline="", encoding="utf8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for x in scored for k in x)))
        writer.writeheader()
        writer.writerows(scored)
    metrics = summarize(scored)
    print(metrics)
    for k in ("source", "size", "state"):
        metrics[k] = {
            v: summarize([x for x in scored if x[k] == v])
            for v in dict.fromkeys(x[k] for x in scored)
            if v is not None
        }
    save("parity_results.json" if dev else "evaluation_metrics.json", metrics)
    stages = (
        "decode",
        "localization",
        "symbols",
        "regions",
        "validation",
        "recognition",
        "encode",
        "forward",
        "total",
        "roundTrip",
    )
    stages = [k + "_ms" for k in stages]
    perf = {
        k: distribution([x[k] for x in scored if x["positive"] and k in x])
        for k in stages
        if any(x["positive"] and k in x for x in scored)
    }
    print(perf)
    save(mode + "_timings.json", perf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["development", "evaluation"])
    main(parser.parse_args().mode)

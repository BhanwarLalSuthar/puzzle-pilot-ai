"""Run development, freeze the recipe, then score one sealed evaluation pass."""

import argparse
import csv
import hashlib
import html
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from math import dist
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from detect_board import annotate  # noqa: E402
from puzzle_pilot.vision import Rect, Settings, Status, detect  # noqa: E402

REPORT = ROOT / "experiments/phase9a"
DATA = ROOT / "datasets/vision/phase9a"
FIELDS = ("size", "theme", "viewport", "dpr", "zoom", "state")
MIN_IOU = 0.98
MARGIN = 0.10


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(name: str, value: dict) -> None:
    (REPORT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def recipe() -> dict:
    files = [
        *sorted((ROOT / "src/puzzle_pilot/vision").glob("*.py")),
        Path(__file__).resolve(),
        ROOT / "scripts/detect_board.py",
        ROOT / "scripts/collect_vision_dataset.py",
        REPORT / "dataset_summary.json",
        REPORT / "detector_config.json",
        REPORT / "development_metrics.json",
    ]
    return dict(
        hashes={p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in files},
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        hardware=platform.processor(),
        system=platform.platform(),
        threads=1,
        sizes=list(range(4, 9)),
        settings=asdict(Settings()),
        selection="One qualifying square only. Max grid score with minimum gap and weakest line.",
        protocol="Development only until freeze. Score sealed images once in manifest order.",
        recall="Accepted positives / positives. Localization requires IoU >= 0.98.",
        grid="Correct size / all positives, including rejects as misses.",
        correct="Localized with correct size and all centers inside the open 10% cell inset.",
        errors="Euclidean pixels. Four corners per accepted positive. Centers for matching sizes.",
        safety="Count unmatched accepted centers as unsafe. Report negative accepts separately.",
        percentiles="Pooled NumPy linear percentiles. Null for empty groups.",
        timing="perf_counter_ns around detect only, all images, one CPU thread, no warmup.",
        targets=dict(
            localized=0.99,
            grid=0.99,
            median_iou=0.98,
            unsafe=0,
            false_accepts=0,
            median_ms_below=100,
        ),
    )


def iou(a: Rect, b: Rect) -> float:
    def area(rect):
        return (rect.right - rect.left) * (rect.bottom - rect.top)

    overlap = max(0, min(a.right, b.right) - max(a.left, b.left)) * max(
        0, min(a.bottom, b.bottom) - max(a.top, b.top)
    )
    return overlap / (area(a) + area(b) - overlap)


def score(row: dict, pred: dict, ms: float) -> dict:
    """Match positions strictly by row-major index after the decision."""
    accepted = pred["status"] == Status.DETECTED
    positive = row["positive"]
    result = {k: row[k] for k in ("id", "split", "positive", *FIELDS)}
    result.update(
        status=pred["status"],
        reason=pred["reason"],
        score=pred["score"],
        predicted=pred["size"],
        accepted=accepted,
        ms=ms,
        iou=None,
        corners=[],
        errors=[],
        inside=0,
        safe=0,
        centers=0,
        grid=False,
        localized=False,
    )
    if not positive:
        outcome = "false_accept" if accepted else "correct_rejection"
    elif not accepted:
        outcome = "rejected"
    else:
        ref = row["boards"][0]
        actual = Rect(*ref["outer"])
        guess = Rect(**pred["outer"])
        overlap = iou(actual, guess)
        result.update(
            iou=overlap,
            localized=overlap >= MIN_IOU,
            grid=pred["size"] == row["size"],
            centers=len(pred["cells"]),
            corners=[dist(a, b) for a, b in zip(actual.corners, guess.corners, strict=True)],
        )
        if result["grid"]:
            for i, (cell, target, bounds) in enumerate(
                zip(pred["cells"], ref["centers"], ref["cells"], strict=True)
            ):
                assert divmod(i, row["size"]) == (cell["row"], cell["col"])
                x, y = cell["center"]
                lft, top, right, bottom = bounds
                clearance = min(
                    (x - lft) / (right - lft),
                    (right - x) / (right - lft),
                    (y - top) / (bottom - top),
                    (bottom - y) / (bottom - top),
                )
                result["inside"] += int(clearance > 0)
                result["safe"] += int(clearance > MARGIN)
                result["errors"].append(dist((x, y), target))
        ok = result["localized"] and result["grid"] and result["safe"] == result["centers"]
        outcome = "correct" if ok else "incorrect"
    return dict(**result, outcome=outcome)


def distribution(values: list) -> dict:
    if not values:
        return dict(n=0, mean=None, median=None, p95=None)
    return dict(
        n=len(values),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def rate(n: int, total: int) -> dict:
    return dict(n=n, total=total, rate=n / total if total else None)


def summarize(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["positive"]]
    neg = len(rows) - len(pos)
    n = len(pos)
    accepted = [r for r in pos if r["accepted"]]
    centers = sum(r["centers"] for r in accepted)
    counts = Counter(r["outcome"] for r in rows)
    return dict(
        images=len(rows),
        positive=n,
        negative=neg,
        recall=rate(len(accepted), n),
        localized=rate(sum(r["localized"] for r in pos), n),
        correct=rate(counts["correct"], n),
        grid=rate(sum(r["grid"] for r in pos), n),
        iou=distribution([r["iou"] for r in accepted]),
        corner_px=distribution([x for r in accepted for x in r["corners"]]),
        center_px=distribution([x for r in accepted for x in r["errors"]]),
        inside=rate(sum(r["inside"] for r in accepted), centers),
        safe=rate(sum(r["safe"] for r in accepted), centers),
        all_inside=rate(sum(r["inside"] == r["centers"] for r in accepted), n),
        all_safe=rate(sum(r["safe"] == r["centers"] for r in accepted), n),
        false_accepts=rate(counts["false_accept"], neg),
        rejected_positive=rate(counts["rejected"], n),
        rejected_all=rate(sum(not r["accepted"] for r in rows), len(rows)),
        incorrect=rate(counts["incorrect"], len(accepted)),
        latency_ms=distribution([r["ms"] for r in rows]),
        positive_ms=distribution([r["ms"] for r in pos]),
        statuses=Counter(r["status"] for r in rows),
    )


def memory() -> dict:
    """OS process working set includes interpreter, decoding and scoring."""
    if os.name == "nt":
        command = f"$p=Get-Process -Id {os.getpid()}; $p.WorkingSet64; $p.PeakWorkingSet64"
        raw = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-Command", command], text=True
        )
        current, peak = map(int, raw.split())
        return dict(working_mib=current / 2**20, peak_mib=peak / 2**20)
    return {}


def measure(split: str) -> None:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    summary = json.loads((REPORT / "dataset_summary.json").read_text())
    folder = DATA / split
    raw = (folder / "manifest.json").read_bytes()
    if sha(raw) != summary[split]["sha256"]:
        raise ValueError("Manifest digest mismatch")
    rows = json.loads(raw)
    results = []
    before = memory()
    with (REPORT / f"{split}_predictions.jsonl").open("x" if split == "evaluation" else "w") as log:
        for row in rows:
            data = (folder / (row["id"] + ".png")).read_bytes()
            if row["split"] != split or sha(data) != row["sha256"]:
                raise ValueError("Image integrity failure")
            pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            assert list(pixels.shape[1::-1]) == row["dimensions"]
            start = perf_counter_ns()
            decision = detect(pixels)
            ms = (perf_counter_ns() - start) / 1e6
            prediction = asdict(decision)
            log.write(json.dumps(dict(id=row["id"], ms=ms, prediction=prediction)) + "\n")
            log.flush()
            results.append(score(row, prediction, ms))
    after = memory()
    metrics = dict(
        overall=summarize(results),
        before=before,
        after=after,
        command=sys.argv,
        completed=datetime.now(UTC).isoformat(),
    )
    for key in FIELDS:
        metrics[key] = {
            group: summarize([r for r in results if str(r[key]) == group])
            for group in sorted({str(r[key]) for r in results})
        }
    write(f"{split}_metrics.json", metrics)
    print(json.dumps(metrics["overall"]))


def review() -> None:
    """Render from saved predictions alone, without repeating inference."""
    folder = REPORT / "annotated_examples"
    folder.mkdir(exist_ok=True)
    examples = []
    results = []
    failures = {}
    for split in ("development", "evaluation"):
        labels = json.loads((DATA / split / "manifest.json").read_text())
        saved = (REPORT / f"{split}_predictions.jsonl").read_text().splitlines()
        seen = set()
        rejected = Counter()
        for label, line in zip(labels, saved, strict=True):
            item = json.loads(line)
            assert item["id"] == label["id"]
            pred = item["prediction"]
            r = score(label, pred, item["ms"])
            results.append(r)
            if not r["accepted"]:
                rejected[r["state"] + " / " + r["status"]] += 1
            group = (r["size"], r["theme"], r["viewport"][0] < 500) if r["positive"] else r["state"]
            if r["outcome"] in ("correct", "correct_rejection"):
                if group in seen:
                    continue
                seen.add(group)
            name = r["id"] + ".png"
            image = cv2.imread(str(DATA / split / name))
            out = annotate(image, pred, label["boards"], r["outcome"])
            if not cv2.imwrite(str(folder / name), out):
                raise OSError(name)
            title = html.escape(f"{split} / {r['id']} / {r['theme']} / {r['outcome']}")
            examples.append(
                f'<a href="annotated_examples/{name}"><img loading="lazy" '
                f'src="annotated_examples/{name}" alt="{title}">{title}</a>'
            )
        failures[split] = dict(
            rejections=rejected,
            errors=[
                r
                for r in results
                if r["split"] == split and r["outcome"] not in ("correct", "correct_rejection")
            ],
        )
    write("failure_analysis.json", failures)
    with (REPORT / "per_image_results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (REPORT / "visual_review.html").write_text(
        """<!doctype html><meta charset="utf-8">
        <title>Phase 9A geometry</title><style>body{font:16px system-ui;margin:3%;color:#223}
        main{display:grid;grid-template-columns:repeat(auto-fit,minmax(285px,1fr));gap:22px}
        img{width:100%;height:300px;object-fit:contain;background:#eee}a{color:#225}</style>
        <h1>Phase 9A · Play geometry</h1><p>Pink shows browser measurements.
        Cyan shows predicted cells. Yellow marks the predicted frame and centers.
        The score measures line evidence. Select any example for full resolution.</p>
        <main>"""
        + "".join(examples)
        + "</main>",
        encoding="utf8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "freeze", "evaluation", "review"])
    stage = parser.parse_args().stage
    protocol = REPORT / "protocol.json"
    if stage == "development":
        if protocol.exists():
            raise FileExistsError("Development is closed")
        measure(stage)
    elif stage == "freeze":
        if protocol.exists():
            raise FileExistsError("Already frozen")
        write("detector_config.json", asdict(Settings()))
        write("protocol.json", dict(frozen=datetime.now(UTC).isoformat(), recipe=recipe()))
    else:
        if json.loads(protocol.read_text())["recipe"] != recipe():
            raise ValueError("Frozen recipe changed")
        if stage == "evaluation":
            with (REPORT / "evaluation_started.txt").open("x") as lock:
                lock.write(datetime.now(UTC).isoformat())
            measure(stage)
        else:
            review()


if __name__ == "__main__":
    main()

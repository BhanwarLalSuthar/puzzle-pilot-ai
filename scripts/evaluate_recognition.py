"""Measure development, freeze, then consume recognition-v1 once."""

import argparse
import csv
import hashlib
import json
import platform
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from evaluate_board_detection import ROOT, memory, sha
from puzzle_pilot.vision import Cell, Detection, Rect, Status
from puzzle_pilot.vision.recognition import Config, _read, recognize
from recognition_metrics import breakdown, score

REPORT = ROOT / "experiments/phase9b"
DATA = ROOT / "datasets/vision/phase9b"
MODES = ("pixels", "reference")


def write(name: str, value: dict) -> None:
    (REPORT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def pinned() -> dict:
    files = [
        *sorted((ROOT / "src/puzzle_pilot/vision").rglob("*.py")),
        *sorted((ROOT / "src/puzzle_pilot/environment").glob("*.py")),
        Path(__file__).resolve(),
        ROOT / "scripts/recognition_metrics.py",
        ROOT / "scripts/evaluate_board_detection.py",
        ROOT / "scripts/collect_recognition.py",
        ROOT / "scripts/collect_vision_dataset.py",
        REPORT / "recognition_config.json",
        DATA / "development/manifest.json",
    ]
    return dict(
        sha256={p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in files},
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        processor=platform.processor(),
        os=platform.platform(),
        threads=1,
        opencl=False,
    )


def protocol() -> dict:
    summary = json.loads((REPORT / "dataset_summary.json").read_bytes())
    if any(
        summary[s]["sha256"] != sha((DATA / s / "manifest.json").read_bytes())
        for s in ("development", "evaluation")
    ):
        raise ValueError("Manifest changed")
    dev = json.loads((REPORT / "development_metrics.json").read_bytes())
    if dev["inputs"] != pinned():
        raise ValueError("Repeat development on current sources before freezing")
    return dict(
        inputs=pinned(),
        dataset=summary,
        dev_metrics=sha((REPORT / "development_metrics.json").read_bytes()),
        config=json.loads((REPORT / "recognition_config.json").read_bytes()),
        selection="All manifest rows in order. No filtering or retries.",
        inference="Save pixel predictions first. Separate DOM geometry diagnostic on positives.",
        recognition="Single Phase 9A detection, consistent dark cuts and similar joins, "
        "N connected components, clear normalized symbols and engine-valid placements.",
        templates="phase9a development play-4-00-notes cells 0,1 and 2,0. See symbols.py.",
        primary="Exact accepted size and oriented partition, queen and note matrices / positives.",
        conditional="Exact accepted observations / accepted positives. Also report each matrix.",
        localization="DETECTED / positives. Negative false accepts / negatives.",
        confusion="Truth rows and predicted columns. Rejected or wrong size counts as missing. "
        "Micro precision, recall and F1 for classes, empty recall and orthogonal boundary PR. "
        "Rejected boards miss all true cuts. Empty denominators null.",
        timing="CPU wall milliseconds around call only, no warmup. Linear median/P95. "
        "Peak Windows evaluator working set includes both passes, decoding and scoring.",
        targets=dict(
            regions=0.99,
            queens=0.99,
            complete=0.99,
            incorrect=0,
            false_accepts=0,
            positive_median_ms_below=200,
        ),
        evaluation_command=["scripts/evaluate_recognition.py", "evaluation"],
    )


def image_path(row: dict) -> Path:
    folder = DATA if row["source"] == "9b" else DATA.parent / "phase9a"
    return folder / row["split"] / (row["id"] + ".png")


def pixels(row: dict) -> np.ndarray:
    data = image_path(row).read_bytes()
    if sha(data) != row["sha256"]:
        raise ValueError("Image changed")
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def reference(row: dict) -> Detection:
    board = row["boards"][0]
    cells = []
    for i, bounds in enumerate(board["cells"]):
        rect = Rect(*bounds)
        cells.append(Cell(*divmod(i, row["size"]), rect, rect.center))
    return Detection(
        Status.DETECTED, outer=Rect(*board["outer"]), size=row["size"], cells=tuple(cells)
    )


def measure(split: str) -> None:
    cfg = Config()
    before = memory()
    manifest = json.loads((DATA / split / "manifest.json").read_bytes())
    metrics = dict(inputs=pinned(), command=sys.argv, start=before)
    records = []
    for mode in MODES:
        rows = manifest if mode == "pixels" else [r for r in manifest if r["positive"]]
        path = REPORT / f"{split}_{mode}.jsonl"
        with path.open("w", encoding="utf8") as out:
            for row in rows:
                image = pixels(row)
                supplied = reference(row) if mode == "reference" else None
                start = perf_counter()
                result = (
                    recognize(image, cfg)
                    if supplied is None
                    else _read(image, supplied, cfg, start)
                )
                ms = (perf_counter() - start) * 1000
                out.write(
                    json.dumps(dict(id=row["id"], ms=ms, result=asdict(result)), allow_nan=False)
                    + "\n"
                )
        scored = []
        with path.open(encoding="utf8") as stream:
            for row, line in zip(rows, stream, strict=True):
                record = json.loads(line)
                assert row["id"] == record["id"]
                scored.append(score(row, record["result"], record["ms"]))
        metrics[mode] = breakdown(scored)
        with path.open("rb") as file:
            metrics[mode]["prediction_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        records.extend(dict(split=split, mode=mode, **r) for r in scored)
        overall = metrics[mode]["overall"]
        print(
            split, mode, overall["correct"], overall["statuses"], overall["positive_ms"], flush=True
        )
    metrics["end"] = memory()
    write(f"{split}_metrics.json", metrics)
    with (REPORT / f"{split}_scores.json").open("w") as out:
        json.dump(records, out)
    if split == "evaluation":
        records = json.loads((REPORT / "development_scores.json").read_bytes()) + records
        with (REPORT / "per_image_results.csv").open("w", newline="") as out:
            writer = csv.DictWriter(
                out, fieldnames=list(dict.fromkeys(k for r in records for k in r))
            )
            writer.writeheader()
            writer.writerows(records)
        write(
            "confusion_matrix.json",
            {
                s: {
                    m: json.loads((REPORT / f"{s}_metrics.json").read_bytes())[m]["overall"][
                        "unconditional"
                    ]["confusion"]
                    for m in MODES
                }
                for s in ("development", "evaluation")
            },
        )
        write(
            "failure_analysis.json",
            dict(
                failures=[
                    r for r in records if r["outcome"] in ("incorrect", "false_accept", "rejected")
                ],
                negative_outcomes=[r for r in records if not r["positive"]],
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "freeze", "evaluation"))
    stage = parser.parse_args().stage
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    frozen = REPORT / "protocol.json"
    if stage == "evaluation":
        if json.loads(frozen.read_bytes()) != protocol():
            raise ValueError("Protocol mismatch")
        with (REPORT / "evaluation_started.json").open("x") as out:
            json.dump(
                dict(
                    protocol_sha256=sha(frozen.read_bytes()),
                    command=sys.argv,
                    started=datetime.now(UTC).isoformat(),
                ),
                out,
            )
        measure(stage)
    elif frozen.exists():
        raise FileExistsError("Sealed study")
    elif stage == "freeze":
        write("protocol.json", protocol())
        print(sha(frozen.read_bytes()))
    else:
        write("recognition_config.json", asdict(Config()))
        measure(stage)


if __name__ == "__main__":
    main()

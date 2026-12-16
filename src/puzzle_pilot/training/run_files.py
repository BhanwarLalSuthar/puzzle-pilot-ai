"""Atomic run artifacts derived from the epoch checkpoint history."""

import csv
import io
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def run_lock(directory: Path) -> Iterator[None]:
    """Allow one writer per run. The OS releases the lock when a process exits."""
    with (directory / ".run.lock").open("ab+") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def atomic_text(path: Path, content: str) -> None:
    """Publish a complete UTF-8 artifact from a temporary sibling."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    """Write portable, strict JSON."""
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def history_row(record: dict) -> dict:
    """Flatten the most frequently compared metrics while retaining full JSONL detail."""
    train = record["training"] or {}
    valid = record["validation"]
    row = {
        key: record[key] for key in ("epoch", "global_step", "learning_rate", "next_learning_rate")
    }
    for label, metrics in (
        ("training", train.get("metrics", {}).get("all", {})),
        ("validation", valid["all"]),
    ):
        for field, key in (
            ("cross_entropy", "cross_entropy"),
            ("target_entropy", "target_entropy"),
            ("kl", "kl_divergence"),
            ("accuracy", "top1_accuracy"),
            ("top3_accuracy", "top3_accuracy"),
            ("correct_mass", "correct_mass"),
        ):
            row[f"{label}_{field}"] = metrics.get(key)
    for name in ("mixed_choice", "empty", "no_singleton", "no_forced"):
        label = {"empty": "empty_board", "no_forced": "no_forced_move"}.get(name, name)
        row[f"{label}_accuracy"] = valid[name]["top1_accuracy"]
        row[f"{label}_samples"] = valid[name]["samples"]
    return row | {
        "validation_puzzles_solved": record["rollout"]["overall"]["solved"],
        "validation_solve_rate": record["rollout"]["overall"]["solve_rate"],
        "gradient_norm": train.get("gradient_norm_mean"),
        "gradient_norm_min": train.get("gradient_norm_min"),
        "gradient_norm_max": train.get("gradient_norm_max"),
        "clipping_frequency": train.get("clipping_frequency"),
        "training_seconds": train.get("seconds"),
        "validation_seconds": record["validation_seconds"],
        "rollout_seconds": record["rollout_seconds"],
        "samples_per_second": train.get("samples_per_second"),
        "gpu_peak_allocated_mib": record["gpu_peak_allocated_mib"],
        "gpu_peak_reserved_mib": record["gpu_peak_reserved_mib"],
    }


def write_history(directory: Path, records: list[dict]) -> None:
    """Regenerate both views from contiguous committed epochs."""
    if not records or [r["epoch"] for r in records] != list(range(len(records))):
        raise ValueError("History must contain contiguous epochs beginning at zero")
    rows = [history_row(record) for record in records]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(directory / "history.csv", buffer.getvalue())
    atomic_text(
        directory / "metrics.jsonl",
        "".join(json.dumps(record, allow_nan=False) + "\n" for record in records),
    )

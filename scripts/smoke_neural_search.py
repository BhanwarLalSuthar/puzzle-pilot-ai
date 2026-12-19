"""Run the fixed Phase 7H.1 CPU smoke matrix on v1.0 validation geometry only."""

import csv
import os
import platform
import random
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.rl.puzzle_source import DEVELOPMENT_DATASET, PuzzleSource
from puzzle_pilot.search import Limits, Policy, SearchConfig, SearchResult, Status, search
from puzzle_pilot.training.run_files import write_json

OUTPUT = Path("experiments/phase7h1")
LIMITS = Limits(
    expanded=1000, generated=5000, evaluations=512, backtracks=1000, seconds=10, table_capacity=1000
)
CASES = (
    ("greedy", None),
    ("top_k", 2),
    ("top_k", 3),
    ("beam", None),
    ("full", None),
    ("hybrid", None),
)


def peak_mib() -> float:
    """Peak resident memory of the process so far, including libraries and both models."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                ("peak", ctypes.c_size_t),
                ("remaining", ctypes.c_size_t * 7),
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def summarize(case: str, results: list[SearchResult]) -> dict:
    stats = [r.stats for r in results]
    latency = [s.elapsed_seconds * 1000 for s in stats]
    counts = {status.value: sum(r.status == status for r in results) for status in Status}
    totals = {
        name: sum(getattr(s, name) for s in stats)
        for name in (
            "backtracks",
            "evaluations",
            "unique_evaluations",
            "forward_calls",
            "duplicates",
            "cache_lookups",
            "cache_hits",
            "cache_misses",
        )
    }
    return dict(
        case=case,
        puzzles=len(results),
        **counts,
        mean_expanded=mean(s.expanded for s in stats),
        median_expanded=median(s.expanded for s in stats),
        median_ms=median(latency),
        p95_ms=float(np.percentile(latency, 95)),
        **totals,
    )


def main() -> None:
    start = perf_counter()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    boards = {}
    for size in range(4, 9):
        source = PuzzleSource.from_dataset(size, "validation")
        for index in source.puzzle_indices[:5]:
            boards[index] = source.empty_board(index)
    if len(boards) != 25:
        raise ValueError("Expected five distinct validation puzzles per size")
    policies = {name: Policy.load(name) for name in ("V2-D", "RL-P2")}
    fingerprints = {name: model_fingerprint(p.model) for name, p in policies.items()}
    cases = [
        (
            name + " " + strategy + (str(k) if k else "4" if strategy == "beam" else ""),
            SearchConfig(strategy, k=k, limits=LIMITS, cache=True),
            policy,
        )
        for strategy, k in CASES
        for name, policy in policies.items()
    ]
    cases.append(("classical", SearchConfig("classical", limits=LIMITS), None))
    out = OUTPUT
    if (out / "protocol.json").exists():
        out = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(exist_ok=True, parents=True)
    write_json(
        out / "protocol.json",
        dict(
            command=sys.orig_argv,
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
            system=platform.platform(),
            cpu=platform.processor(),
            logical_cpus=os.cpu_count(),
            threads=torch.get_num_threads(),
            device="cpu",
            seed=42,
            models=fingerprints,
            split="v1.0 validation",
            selection="lowest five indices per size",
            dataset_sha256=read_json(DEVELOPMENT_DATASET / "manifest.json")["semantic_fingerprint"],
            indices=list(boards),
            configs={case: asdict(config) for case, config, _ in cases},
            warmup="one ranking per policy and size",
        ),
    )
    for policy in policies.values():
        for board in list(boards.values())[::5]:
            policy.rank(board)
    summary = []
    records = {}
    begin = perf_counter()
    for case, config, policy in cases:
        results = [search(board, config, policy) for board in boards.values()]
        records[case] = {
            i: dict(
                size=r.size,
                status=r.status,
                budget=r.budget,
                actions=r.actions,
                stats=asdict(r.stats),
            )
            for i, r in zip(boards, results, strict=True)
        }
        row = summarize(case, results)
        summary.append(row)
        print(case, row["SOLVED"], "solved,", row["BUDGET_EXHAUSTED"], "budget stops")
    elapsed = perf_counter() - begin
    after = {name: model_fingerprint(p.model) for name, p in policies.items()}
    if after != fingerprints:
        raise RuntimeError("Actor parameters changed")
    write_json(
        out / "results.json",
        dict(
            summary=summary,
            records=records,
            models_after=after,
            matrix_seconds=elapsed,
            through_verification_seconds=perf_counter() - start,
            peak_process_mib=peak_mib(),
        ),
    )
    with (out / "summary.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(out)


if __name__ == "__main__":
    main()

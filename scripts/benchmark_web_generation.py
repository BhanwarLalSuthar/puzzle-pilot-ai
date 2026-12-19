"""Measure the local API generator with fixed seeds, excluding HTTP overhead."""

import sys
from pathlib import Path
from statistics import median
from time import perf_counter


def main() -> None:
    """Time each size independently, using the same 100 seeds per size."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.api.game import generate_board

    print("size  samples  median_ms  p95_ms  max_ms")
    for size in range(4, 9):
        samples = []
        for seed in range(100):
            start = perf_counter()
            generate_board(size, seed)
            samples.append((perf_counter() - start) * 1000)
        print(
            size,
            len(samples),
            *(round(t, 2) for t in (median(samples), sorted(samples)[94], max(samples))),
        )


if __name__ == "__main__":
    main()

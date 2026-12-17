"""Freeze precedent artifacts and benchmark eight generator configurations."""

import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.phase6_sources import freeze_sources
    from puzzle_pilot.generation.benchmark import compare_strategies
    from puzzle_pilot.training.run_files import write_json

    directory = Path("experiments/phase6a")
    frozen = freeze_sources(directory)
    output = directory / "generation_benchmark.json"
    if output.exists():
        raise FileExistsError(output)
    report = compare_strategies(
        attempts=128,
        seconds=15,
        seeds=(60017, 60029, 60041),
        exclude=set(frozen["excluded_puzzles"]),
        progress=lambda line: print(line, flush=True),
    )
    write_json(output, report)
    print(output)


if __name__ == "__main__":
    main()

"""Profile and run the CUDA supervised experiment, or resume an existing run."""

import argparse
import sys
from pathlib import Path
from time import perf_counter


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.training.experiment import new_directory, run_experiment
    from puzzle_pilot.training.experiment_config import ExperimentConfig
    from puzzle_pilot.training.profiling import profile_updates
    from puzzle_pilot.training.run_files import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--resume", type=Path, help="Run directory containing checkpoints/last.pt")
    parser.add_argument("--output", type=Path, help="Unused directory for a new run")
    args = parser.parse_args()
    if args.resume and args.output:
        parser.error("--output applies only to new runs")
    if args.resume:
        directory = args.resume
        config = ExperimentConfig.load(directory / "config.json")
    else:
        config = ExperimentConfig.load(args.config)
        directory = new_directory(config, args.output)
        print(f"Experiment directory {directory}", flush=True)
        profile = profile_updates(config)
        write_json(directory / "profile.json", profile)
        print(f"CUDA profile saved to {directory / 'profile.json'}", flush=True)

    started = perf_counter()
    summary = run_experiment(directory, config, resume=bool(args.resume))
    print(
        f"{summary['stop_reason']} after {summary['completed_epochs']} epochs and "
        f"{summary['global_step']} updates. Invocation wall time {perf_counter() - started:.2f}s. "
        f"Artifacts in {directory}.",
        flush=True,
    )


if __name__ == "__main__":
    main()

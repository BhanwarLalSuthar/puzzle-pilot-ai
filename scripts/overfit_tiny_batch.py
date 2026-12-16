"""Memorize one fixed 6x6 training batch and save diagnostic measurements."""

import argparse
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

CHECKS = (0, 1, 10, 25, 50, 100, 200, 300, 400, 500)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from _supervised_diagnostics import configure, fixed_mixed_batch, new_model, region_lookup
    from puzzle_pilot.data.loaders import transfer_batch
    from puzzle_pilot.data.storage import write_json
    from puzzle_pilot.data.torch_dataset import PuzzleDataset
    from puzzle_pilot.training import (
        SupervisedConfig,
        decision_slices,
        evaluation_step,
        make_adamw,
        train_step,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument(
        "--model-config", type=Path, default=Path("configs/models/puzzlepilot_v1.json")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/training/supervised_v1.json"))
    args = parser.parse_args()
    config = SupervisedConfig.load(args.config)
    device = configure(config.seed)
    data = PuzzleDataset(args.dataset, "train", board_sizes=(6,), verification="none")
    host_batch = fixed_mixed_batch(data, config.batch_size, config.seed)
    slices = decision_slices(host_batch, region_lookup(args.dataset))
    batch = transfer_batch(host_batch, device)
    model = new_model(args.model_config, config, device)
    optimizer = make_adamw(model, config)
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    elapsed_steps = 0.0
    history = []
    last_norm = None
    print(f"Tiny-batch diagnostic only. {len(batch['state_id'])} fixed 6x6 train states, {device}.")
    print(
        "step cross_entropy target_entropy KL top1 correct_mass grad_before training_s", flush=True
    )
    for step in range(CHECKS[-1] + 1):
        if step:
            update_start = perf_counter()
            update = train_step(
                model,
                optimizer,
                batch,
                device,
                config,
                strict=False,
                collect_metrics=False,
            )
            if step in CHECKS:
                if device == "cuda":
                    torch.cuda.synchronize()
                last_norm = update.gradient_norm_before.item()
            elapsed_steps += perf_counter() - update_start
        if step in CHECKS:
            metrics = evaluation_step(model, batch, device, slices=slices)
            result = metrics["all"]
            history.append(
                {
                    "step": step,
                    "metrics": {key: asdict(value) for key, value in metrics.items()},
                    "gradient_norm_before": last_norm,
                    "training_seconds": elapsed_steps,
                }
            )
            gradient = f"{last_norm:.6f}" if last_norm is not None else "-"
            print(
                f"{step:4d} {result.cross_entropy:.8f} {result.target_entropy:.8f} "
                f"{result.kl_divergence:.8f} {result.top1_accuracy:.2%} "
                f"{result.correct_mass:.4%} {gradient} {elapsed_steps:.3f}",
                flush=True,
            )
    objectives = {
        "top1_at_least_98_percent": result.top1_accuracy >= 0.98,
        "correct_mass_at_least_98_percent": result.correct_mass >= 0.98,
        "kl_below_point_03": result.kl_divergence < 0.03,
    }
    out_dir = Path("experiments/phase5a")
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"tiny-batch-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    write_json(
        output,
        {
            "purpose": "training-only fixed-batch memorization diagnostic",
            "dataset_fingerprint": data.semantic_fingerprint,
            "model": asdict(model.config),
            "training": asdict(config),
            "device": device,
            "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "python": sys.version,
            "command": sys.argv,
            "state_ids": list(batch["state_id"]),
            "depths": batch["placed_queen_count"].tolist(),
            "objectives": objectives,
            "elapsed_wall_seconds": perf_counter() - start,
            "history": history,
        },
    )
    print(f"Objectives: {objectives}")
    print(f"Saved identifiers and measurements to {output}")


if __name__ == "__main__":
    main()

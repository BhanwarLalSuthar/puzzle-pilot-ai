"""Isolated CUDA update timings on representative training shards."""

from collections import defaultdict
from functools import partial
from statistics import median
from time import perf_counter

import torch

from puzzle_pilot.models import PuzzlePolicyNetwork

from .experiment import configure
from .experiment_config import ExperimentConfig
from .optimizer import make_adamw
from .steps import train_step
from .trainer import experiment_loader


def profile_updates(config: ExperimentConfig, *, iterations: int = 12) -> dict:
    """Compare update paths and time individual stages with deliberate synchronization."""
    configure(config.training.seed, "cuda")
    loader = experiment_loader(config, "train")
    representative = {}
    sizes = loader.dataset.size_buckets
    for batch in loader:
        size = batch["features"].shape[-1]
        if size in {min(sizes), max(sizes)}:
            representative.setdefault(size, batch)
        if len(representative) == len({min(sizes), max(sizes)}):
            break

    measurements = {}
    for size, batch in sorted(representative.items()):
        timings = defaultdict(list)
        model = PuzzlePolicyNetwork(config.model).cuda()
        optimizer = make_adamw(model, config.training)

        update = partial(
            train_step,
            model,
            optimizer,
            batch,
            "cuda",
            config.training,
            strict=False,
            defer_metrics=True,
        )

        for _ in range(5):
            update()

        for deferred in (False, True):
            for _ in range(iterations):
                torch.cuda.synchronize()
                start = perf_counter()
                update(defer_metrics=deferred)
                torch.cuda.synchronize()
                timings["deferred_wall_ms" if deferred else "immediate_wall_ms"].append(
                    (perf_counter() - start) * 1000
                )

        def mark(name: str, timings=timings) -> None:
            nonlocal start
            torch.cuda.synchronize()
            now = perf_counter()
            timings[name].append((now - start) * 1000)
            start = now

        for _ in range(iterations):
            torch.cuda.synchronize()
            start = perf_counter()
            update(mark=mark)
        measurements[str(size)] = {
            "batch_size": len(batch["state_id"]),
            "median_ms": {name: median(values) for name, values in timings.items()},
        }
    return {
        "iterations_per_path_and_size": iterations,
        "per_size": measurements,
        "method": (
            "Wall timings fence the complete update. Stage timings fence each stage, "
            "so host-read stages measure an already drained queue and stage medians "
            "are not additive estimates of normal throughput."
        ),
    }

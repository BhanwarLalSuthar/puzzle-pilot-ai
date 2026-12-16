"""Measure forward and diagnostic backward latency on real training batches."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import Tensor


def _measure(operation: Callable[[], object], device: str, repeats: int) -> tuple[float, str, str]:
    cuda = device == "cuda"
    for _ in range(2):
        operation()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        operation()
        if cuda:
            torch.cuda.synchronize()
        seconds.append(perf_counter() - start)
    allocated = f"{torch.cuda.max_memory_allocated() / 2**20:.2f}" if cuda else "-"
    reserved = f"{torch.cuda.max_memory_reserved() / 2**20:.2f}" if cuda else "-"
    return median(seconds) * 1000, allocated, reserved


def _measure_case(model, source: Tensor, selected: Tensor, device: str, repeats: int) -> tuple:
    copy_ms = "-"
    if device == "cuda":
        copy_ms = f"{_measure(lambda: source.to(device), device, repeats)[0]:.3f}"
        torch.cuda.empty_cache()
    features = source.to(device)
    chosen = selected.to(device)

    @torch.inference_mode()
    def infer() -> None:
        model(features)

    def diagnostic() -> None:
        model(features).gather(1, chosen).mean().backward()
        model.zero_grad(set_to_none=True)

    model.eval()
    inference = _measure(infer, device, repeats)
    if device == "cuda":
        torch.cuda.empty_cache()
    model.train()
    gradients = _measure(diagnostic, device, repeats)
    return copy_ms, inference, gradients


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.loaders import make_loader
    from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--budget-seconds", type=float, default=120)
    args = parser.parse_args()
    if args.repeats < 2 or not 0 < args.budget_seconds < float("inf"):
        parser.error("Use at least two repeats and a finite positive wall budget")
    torch.set_num_threads(4)
    data = make_loader(args.dataset, "train").dataset
    sizes = (4, 6, 8)
    batch_sizes = (1, 16, 32, 64, 128)
    batches = {}
    for size in sizes:
        indices = data.size_buckets[size]
        if len(indices) < max(batch_sizes):
            raise ValueError(f"Benchmark needs 128 real train states for size {size}")
        samples = [data[i] for i in indices[:128]]
        batches[size] = (
            torch.stack([s["features"] for s in samples]),
            torch.stack([s["legal_action_mask"] for s in samples]).int().argmax(1, keepdim=True),
        )
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    if "cuda" not in devices:
        print(f"CUDA unavailable (torch runtime {torch.version.cuda}); benchmarking CPU.")
    else:
        print(torch.cuda.get_device_name())
    print(f"{args.repeats} timed repetitions after two warmups per measurement. CPU threads: 4.")
    print("Forward uses inference_mode; backward uses one selected legal logit per board.")
    print("Transfer times cover features only; CUDA peaks include resident weights and input.")
    print(
        "device size batch infer_ms samples/s backward_ms copy_ms "
        "infer_alloc/res MiB diag_alloc/res MiB"
    )
    start = perf_counter()
    for device in devices:
        model = PuzzlePolicyNetwork(PolicyConfig()).to(device)
        print(f"{device} parameter bytes: {model.parameter_bytes():,}", flush=True)
        for size in sizes:
            features, chosen = batches[size]
            for count in batch_sizes:
                if perf_counter() - start >= args.budget_seconds:
                    print("Wall budget reached between cases.")
                    return
                try:
                    copy, forward, backward = _measure_case(
                        model,
                        features[:count],
                        chosen[:count],
                        device,
                        args.repeats,
                    )
                    print(
                        f"{device} {size} {count} {forward[0]:.3f} {count * 1000 / forward[0]:.0f} "
                        f"{backward[0]:.3f} {copy} {forward[1]}/{forward[2]} "
                        f"{backward[1]}/{backward[2]}",
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError:
                    print(f"{device} {size} {count}: CUDA out of memory", flush=True)
                finally:
                    model.zero_grad(set_to_none=True)
                    if device == "cuda":
                        torch.cuda.empty_cache()
        del model
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

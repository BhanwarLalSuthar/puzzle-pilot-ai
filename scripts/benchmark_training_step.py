"""Time complete AdamW updates on isolated real training batches."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.utils.data import default_collate


def _tensor_bytes(tensors) -> int:
    return sum(value.numel() * value.element_size() for value in tensors)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from _supervised_diagnostics import configure, new_model
    from puzzle_pilot.data.torch_dataset import PuzzleDataset
    from puzzle_pilot.training import SupervisedConfig, make_adamw, train_step

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument(
        "--model-config", type=Path, default=Path("configs/models/puzzlepilot_v1.json")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/training/supervised_v1.json"))
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--budget-seconds", type=float, default=180)
    args = parser.parse_args()
    if args.repeats < 2 or not 0 < args.budget_seconds < float("inf"):
        parser.error("Use at least two repeats and a finite positive wall budget")
    config = SupervisedConfig.load(args.config)
    device = configure(config.seed)
    cuda = device == "cuda"
    data = PuzzleDataset(args.dataset, "train", board_sizes=(4, 6, 8), verification="none")
    print(
        f"FP32 {device} isolated train updates, {args.repeats} repeats per case after two warmups."
    )
    print(
        "Includes host-to-device transfer, forward, loss and gradient guards, backward, clipping, "
        "and AdamW. Host collation and reporting metrics are outside the measurement."
    )
    print(
        "size batch first_ms median_ms samples/s first_alloc/res MiB steady_alloc/res MiB "
        "param_B grad_B optimizer_total_B optimizer_cuda_B",
        flush=True,
    )

    def measure_case(size: int, count: int) -> str:
        settings = replace(config, batch_size=count)
        indices = data.size_buckets[size][:count]
        if len(indices) != count:
            raise ValueError(f"Need {count} train states of size {size}")
        batch = default_collate([data[index] for index in indices])
        model = new_model(args.model_config, settings, device)
        optimizer = make_adamw(model, settings)

        def sync() -> None:
            if cuda:
                torch.cuda.synchronize()

        def update() -> float:
            sync()
            start = perf_counter()
            train_step(
                model, optimizer, batch, device, settings, strict=False, collect_metrics=False
            )
            sync()
            return (perf_counter() - start) * 1000

        def peaks() -> str:
            return (
                (
                    f"{torch.cuda.max_memory_allocated() / 2**20:.2f}/"
                    f"{torch.cuda.max_memory_reserved() / 2**20:.2f}"
                )
                if cuda
                else "-/-"
            )

        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        first = update()
        first_peaks = peaks()
        for _ in range(2):
            update()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        latency = median(update() for _ in range(args.repeats))
        steady_peaks = peaks()
        gradients = _tensor_bytes(p.grad for p in model.parameters() if p.grad is not None)
        state = [
            tensor
            for values in optimizer.state.values()
            for tensor in values.values()
            if isinstance(tensor, torch.Tensor)
        ]
        gpu_bytes = _tensor_bytes(value for value in state if value.is_cuda)
        return (
            f"{size} {count} {first:.3f} {latency:.3f} {count * 1000 / latency:.0f} "
            f"{first_peaks} {steady_peaks} {model.parameter_bytes()} {gradients} "
            f"{_tensor_bytes(state)} {gpu_bytes}"
        )

    start = perf_counter()
    for size in (4, 6, 8):
        for count in (16, 32, 64, 128):
            if perf_counter() - start >= args.budget_seconds:
                print("Wall budget reached between complete cases.")
                return
            try:
                print(measure_case(size, count), flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"{size} {count}: CUDA out of memory", flush=True)
            finally:
                if cuda:
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

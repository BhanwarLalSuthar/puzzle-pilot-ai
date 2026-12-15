"""Compare loader startup, warmed CPU epochs, and separately timed CUDA transfers."""

import argparse
import ctypes
import sys
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import torch
from torch.utils.data import DataLoader


def _parent_memory_mib() -> float | None:
    """Return current parent working set on Windows, or peak RSS on POSIX."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("page_fault_count", wintypes.DWORD),
                *(
                    (name, ctypes.c_size_t)
                    for name in (
                        "peak_working_set",
                        "working_set",
                        "peak_paged_pool",
                        "paged_pool",
                        "peak_nonpaged_pool",
                        "nonpaged_pool",
                        "pagefile",
                        "peak_pagefile",
                    )
                ),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        )
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return counters.working_set / 2**20
        return None
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (2**20 if sys.platform == "darwin" else 1024)
    except ImportError:
        return None


def _epoch(loader: DataLoader, examples: dict[int, dict] | None = None) -> dict[str, Any]:
    start = perf_counter()
    iterator = iter(loader)
    first = next(iterator)
    first_done = perf_counter()
    batch_times = []
    elapsed_load = 0.0
    samples = len(first["state_id"])
    if examples is not None:
        examples[int(first["board_size"][0])] = first
    while True:
        batch_start = perf_counter()
        batch = next(iterator, None)
        if batch is None:
            break
        elapsed = perf_counter() - batch_start
        elapsed_load += elapsed
        batch_times.append(elapsed * 1000)
        samples += len(batch["state_id"])
        if examples is not None:
            examples.setdefault(int(batch["board_size"][0]), batch)
    if samples != len(loader.dataset):
        raise RuntimeError(f"Epoch loaded {samples} of {len(loader.dataset)} rows")
    return {
        "epoch_s": perf_counter() - start,
        "first_ms": (first_done - start) * 1000,
        "steady_rate": (samples - len(first["state_id"])) / elapsed_load if elapsed_load else 0.0,
        "batch_ms": batch_times,
    }


def _transfer_examples(examples: dict[int, dict]) -> tuple[float, float]:
    from puzzle_pilot.data.loaders import transfer_batch

    times = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for batch in examples.values():
        warm = transfer_batch(batch, "cuda", non_blocking=True)
        torch.cuda.synchronize()
        del warm
        for _ in range(3):
            torch.cuda.synchronize()
            start = perf_counter()
            moved = transfer_batch(batch, "cuda", non_blocking=True)
            torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1000)
            del moved
    peak_kib = torch.cuda.max_memory_allocated() / 1024
    torch.cuda.empty_cache()
    return median(times), peak_kib


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.integrity import verify_dataset
    from puzzle_pilot.data.loaders import LoaderConfig, make_loader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument("--budget-seconds", type=float, default=240)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if not 0 < args.budget_seconds < float("inf") or args.repeats < 2:
        parser.error("Use a finite positive budget and at least two repetitions")
    verify_dataset(args.dataset)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.init()
    modes = list(product((0, 2), (False, True) if cuda else (False,), (16, 32, 64, 128)))
    deadline = perf_counter() + args.budget_seconds
    print(
        "Train only. One cold epoch/warmup, then repeated complete epochs. "
        "Two workers persist across timed repeats.",
        flush=True,
    )
    print(
        "Steady rate excludes first batch; RSS is parent only (Windows working set / POSIX peak)."
    )
    print("Transfers are timed separately with CUDA synchronization. GPU KiB is transfer only.")
    print(
        "bs workers pin init_ms cold_first_ms cold_s warm_s samples/s batch_ms "
        "copy_ms gpu_KiB rss_MiB",
        flush=True,
    )
    completed = 0
    for workers, pin, batch_size in modes:
        if perf_counter() >= deadline:
            break
        start = perf_counter()
        loader = make_loader(
            args.dataset,
            "train",
            LoaderConfig(
                batch_size=batch_size,
                num_workers=workers,
                pin_memory=pin,
                persistent_workers=bool(workers),
                worker_timeout=25 if workers else 0,
            ),
            verification="none",
        )
        init_ms = (perf_counter() - start) * 1000
        examples: dict[int, dict] = {}
        cold = _epoch(loader, examples if cuda else None)
        warm = []
        for epoch in range(args.repeats):
            if perf_counter() >= deadline:
                break
            loader.batch_sampler.set_epoch(epoch + 1)
            warm.append(_epoch(loader))
        if len(warm) != args.repeats:
            del loader
            break
        transfer = "n/a n/a"
        if cuda:
            copy_ms, peak = _transfer_examples(examples)
            transfer = f"{copy_ms:.3f} {peak:.1f}"
        rss = _parent_memory_mib()
        print(
            f"{batch_size} {workers} {pin} {init_ms:.3f} {cold['first_ms']:.2f} "
            f"{cold['epoch_s']:.3f} {median(r['epoch_s'] for r in warm):.3f} "
            f"{median(r['steady_rate'] for r in warm):.0f} "
            f"{median(t for r in warm for t in r['batch_ms']):.3f} {transfer} "
            f"{f'{rss:.1f}' if rss is not None else 'n/a'}",
            flush=True,
        )
        del loader, examples
        completed += 1
    print(
        f"Completed {completed}/{len(modes)} configurations. "
        "Wall budget is checked between complete epochs."
    )


if __name__ == "__main__":
    main()

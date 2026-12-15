"""Report Python/GPU environment details and run CUDA computation smoke tests."""

from __future__ import annotations

import platform
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn


def _print_system_information() -> None:
    """Print available system, NumPy, PyTorch, and CUDA device information."""
    print(f"Operating system: {platform.platform()}")
    print(f"Python version: {platform.python_version()}")
    print(f"Python executable: {sys.executable}")
    print(f"NumPy version: {np.__version__}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda or 'unavailable'}")
    cudnn_version = torch.backends.cudnn.version()
    print(f"cuDNN version: {cudnn_version if cudnn_version is not None else 'unavailable'}")

    if not torch.cuda.is_available():
        print("GPU device: unavailable")
        print("GPU memory: unavailable")
        print("GPU compute capability: unavailable")
        print("Diagnostics: verify the driver, CUDA PyTorch wheel, and device visibility.")
        return

    device_index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device_index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    print(f"GPU device: {properties.name}")
    print(f"Total GPU memory: {total_bytes / (1024**3):.2f} GiB")
    print(f"Available GPU memory: {free_bytes / (1024**3):.2f} GiB")
    print(f"GPU compute capability: {properties.major}.{properties.minor}")


def _verify_matrix_multiplication(device: torch.device) -> None:
    """Multiply two random CUDA matrices and check result integrity and runtime."""
    left = right = result = None
    try:
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        left = torch.randn((1024, 1024), device=device)
        right = torch.randn((1024, 1024), device=device)
        result = torch.matmul(left, right)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        if result.device.type != "cuda":
            raise RuntimeError("Matrix multiplication result is not on CUDA.")
        if not torch.isfinite(result).all().item():
            raise RuntimeError("Matrix multiplication produced non-finite values.")
        print(f"CUDA matrix multiplication: PASS ({elapsed:.4f} seconds)")
    finally:
        del left, right, result
        torch.cuda.empty_cache()


def _verify_training_step(device: torch.device) -> None:
    """Check forward/backward propagation and an Adam update on the GPU."""
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    inputs = torch.randn((32, 64), device=device)
    labels = torch.randint(0, 64, (32,), device=device)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    gradients_finite = all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    )
    if not gradients_finite:
        raise RuntimeError("One or more model gradients are missing or non-finite.")
    optimizer.step()
    torch.cuda.synchronize(device)

    parameters_updated = any(
        not torch.equal(previous, current.detach())
        for previous, current in zip(before, model.parameters(), strict=True)
    )
    if not parameters_updated:
        raise RuntimeError("Adam optimizer step did not update model parameters.")
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("Model parameters are not all on CUDA.")
    print(f"GPU neural network forward/backward/Adam smoke test: PASS (loss={loss.item():.6f})")


def main() -> int:
    """Run environment diagnostics and return a failing status if CUDA checks fail."""
    _print_system_information()
    if not torch.cuda.is_available():
        print("GPU verification: FAILED (CUDA is unavailable).")
        return 1

    device = torch.device("cuda")
    try:
        _verify_matrix_multiplication(device)
        _verify_training_step(device)
    except Exception:
        print("GPU verification: FAILED")
        traceback.print_exc()
        return 1
    finally:
        torch.cuda.empty_cache()

    print("GPU verification: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

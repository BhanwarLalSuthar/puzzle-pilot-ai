"""Verify the specified trajectory and clipping table without any model or data."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from puzzle_pilot.rl.advantages import compute_gae
from puzzle_pilot.rl.ppo_losses import clipped_policy
from puzzle_pilot.training.run_files import write_json


def verify() -> dict:
    def column(values):
        return torch.tensor(values, dtype=torch.float64)[:, None]

    inputs = (
        column([0, 0, 0, 1]),
        column([0.2, 0.4, 0.6, 0.8]),
        column([0.4, 0.6, 0.8, 0]),
        column([0, 0, 0, 1]).bool(),
        column([0] * 4).bool(),
    )
    result = compute_gae(*inputs)
    expected = ([0.2] * 4, [0.741975, 0.5705, 0.39, 0.2], [0.941975, 0.9705, 0.99, 1])
    for actual, reference in zip(result, expected, strict=True):
        torch.testing.assert_close(actual, column(reference), atol=1e-12, rtol=0)
    torch.testing.assert_close(compute_gae(*inputs, gae_lambda=0).raw, result.deltas)
    torch.testing.assert_close(compute_gae(*inputs, gae_lambda=1).targets, column([1] * 4))
    ratios = column([1.5, 0.5, 1.5, 0.5]).flatten()
    adv = column([2, 2, -2, -2]).flatten()
    terms = clipped_policy(ratios.log(), torch.zeros_like(adv), adv)
    torch.testing.assert_close(terms.objective, column([2.4, 1, -3, -1.6]).flatten())
    if not math.isclose(terms.loss.item(), 0.3):
        raise ValueError("Wrong policy loss sign")
    return {
        "verified": True,
        "deltas": result.deltas.flatten().tolist(),
        "advantages": result.raw.flatten().tolist(),
        "targets": result.targets.flatten().tolist(),
        "objectives": terms.objective.tolist(),
        "loss": terms.loss.item(),
        "ratios": ratios.tolist(),
        "signs": adv.tolist(),
        "lambda_boundaries": True,
    }


if __name__ == "__main__":
    output = Path("experiments/phase7d")
    output.mkdir(parents=True, exist_ok=True)
    results = verify()
    write_json(output / "math.json", results)
    print(results)

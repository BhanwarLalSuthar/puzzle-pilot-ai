"""Independent completed-return checks and matched KL on the original greedy path."""

from pathlib import Path

import numpy as np
import torch

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.training.run_files import write_json

from .actor_critic_policy import ActorCriticRolloutPolicy
from .diagnostics import make_collector, scheduled_collection
from .ppo_diagnostics import SOURCE, restore_actor_critic, setup
from .ppo_metrics import exact_kl, predict
from .puzzle_source import PuzzleSource
from .stabilization import SEEDS, fixed_states


def errors(predictions, returns) -> dict:
    """Score against realized returns and the best in-sample constant."""
    y = np.asarray(returns, dtype=float)
    residual = np.asarray(predictions, dtype=float) - y
    variance = float(y.var())
    return dict(
        n=len(y),
        mse=float(np.mean(residual**2)),
        mae=float(np.abs(residual).mean()),
        bias=float(residual.mean()),
        constant_mse=variance,
        constant=float(y.mean()),
        ev=float(1 - residual.var() / variance) if variance else None,
    )


def completed(model, source) -> list[dict]:
    """Join each pre-action prediction to the completed episode via schedule position."""
    rows = []
    for seed in (801, 802, 803):
        policy = ActorCriticRolloutPolicy(model, seed=seed, stochastic=True)
        collector = make_collector(source, policy, 32, seed)
        paths = [[] for _ in source.puzzle_indices]

        def observe(t, active, paths=paths):
            for slot, value, info in zip(t.slots, t.policy.values, t.before.infos, strict=True):
                path = paths[active[slot]]
                if info["queen_count"] != len(path):
                    raise ValueError("Unexpected depth")
                path.append(value.item())

        result = scheduled_collection(collector, source.puzzle_indices, on_step=observe)
        for path, e in zip(paths, result["episodes"], strict=True):
            if len(path) != e["length"] or e["end_reason"] not in ("solved", "dead_end"):
                raise ValueError("Incomplete diagnostic episode")
            rows.append(
                dict(seed=seed, puzzle=e["puzzle_index"], values=path, reward=e["total_reward"])
            )
    return rows


def quality(rows: list[dict]) -> dict:
    pairs = [(depth, value, r["reward"]) for r in rows for depth, value in enumerate(r["values"])]
    result = errors([v for _, v, _ in pairs], [y for _, _, y in pairs])
    result["depth"] = {}
    for depth in sorted({d for d, _, _ in pairs}):
        values, targets = zip(*[(v, y) for d, v, y in pairs if d == depth], strict=True)
        result["depth"][str(depth)] = errors(values, targets)
    # Same empty board, independent action streams. A disagreement is observable noise.
    outcomes = {}
    for row in rows:
        outcomes.setdefault(row["puzzle"], set()).add(row["reward"])
    result["mixed_starts"] = sum(len(s) > 1 for s in outcomes.values())
    return result


@torch.no_grad()
def diagnose(root: Path) -> None:
    """Read immutable cycle weights, keeping the independent observations in sidecars."""
    setup()
    model = restore_actor_critic(SOURCE, "cuda").eval().requires_grad_(False)
    fixed = fixed_states(model)
    original, _ = predict(model, fixed, 128)
    source = PuzzleSource.from_dataset(6, "validation")
    initial = completed(model, source)
    write_json(root / "initial_diagnostic.json", initial)
    for arm in read_json(root / "protocol.json")["settings"]:
        for seed in SEEDS:
            folder = root / arm / str(seed)
            history = read_json(folder / "history.json")
            curve = [0.0]
            for row in history["rows"][1:]:
                i = row["cycle"]
                path = folder / ("final.pt" if i == 10 else f"cycle{i}.pt")
                saved = torch.load(path, map_location="cpu", weights_only=True)
                model.load_state_dict(saved["model"])
                if model_fingerprint(model) != row["policy_version"]:
                    raise ValueError("Checkpoint mismatch")
                logits, _ = predict(model, fixed, 128)
                curve.append(exact_kl(logits, original, fixed["action_masks"]).mean().item())
            write_json(
                folder / "diagnostic.json",
                dict(
                    current_to_reference=curve,
                    episodes=completed(model, source),
                    version=model_fingerprint(model),
                ),
            )
            print("Scored", arm, seed, flush=True)

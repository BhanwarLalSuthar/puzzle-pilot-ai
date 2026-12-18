"""Demonstrate deterministic outcomes and seeded legal random episodes."""

import json
import platform
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gymnasium as gym
import numpy as np

from puzzle_pilot.rl import PuzzlePilotEnv, PuzzleSource
from puzzle_pilot.rl.agents import sample_legal_action
from puzzle_pilot.rl.puzzle_source import SIZES
from puzzle_pilot.training.run_files import write_json

FIXTURE = [[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 2, 1]]
DEMONSTRATIONS = (
    ((1, 7, 8, 14), "solved", (0.0, 0.0, 0.0, 1.0)),
    ((2, 4, 13), "dead_end", (0.0, 0.0, -1.0)),
    ((1, 1), "illegal_action", (0.0, -1.0)),
)
SEED = 42
EPISODES = 100
OUTPUT = Path("experiments/phase7a")


def demonstrate() -> list[dict]:
    """Show the corrected fixture and a separate failure of each kind."""
    results = []
    source = PuzzleSource.from_fixtures(4, [FIXTURE])
    env = PuzzlePilotEnv(4, source=source, render_mode="ansi")
    for actions, expected, rewards in DEMONSTRATIONS:
        env.reset(seed=SEED)
        observed = []
        for action in actions:
            _, reward, terminated, truncated, info = env.step(action)
            observed.append(reward)
            print(f"{expected:14} action {action:2} reward {reward:+.1f} {info['board_status']}")
        if (
            tuple(observed) != rewards
            or info["end_reason"] != expected
            or not (terminated and not truncated)
        ):
            raise RuntimeError(f"Fixture did not reach expected outcome {expected}")
        print(env.render())
        results.append(
            {
                "actions": actions,
                "rewards": observed,
                "return": sum(observed),
                "end_reason": expected,
                "queen_count": info["queen_count"],
            }
        )
    env.close()
    return results


def random_smoke() -> dict:
    """Run seeded episodes from training layouts, with a separate agent RNG."""
    results = {}
    for size in SIZES:
        env = PuzzlePilotEnv(size)
        env.action_space.seed(SEED + 100 + size)
        lengths, returns = [], []
        counts = Counter()
        for episode in range(EPISODES):
            _, info = env.reset(seed=SEED + size if episode == 0 else None)
            total = 0.0
            for _ in range(size):
                action = sample_legal_action(env.action_space, info["action_mask"])
                _, reward, terminated, truncated, info = env.step(action)
                total += reward
                if terminated or truncated:
                    counts[info["end_reason"]] += 1
                    break
            else:
                raise RuntimeError("A placement-only episode exceeded the board size")
            lengths.append(info["episode_step"])
            returns.append(total)
        env.close()
        results[str(size)] = {
            "episodes": len(lengths),
            "solved": counts["solved"],
            "dead_ends": counts["dead_end"],
            "illegal": counts["illegal_action"],
            "mean_steps": mean(lengths),
            "mean_return": mean(returns),
            "min_return": min(returns),
            "max_return": max(returns),
        }
        if counts["illegal_action"] or counts["time_limit"]:
            raise RuntimeError("The legal random policy produced an unexpected outcome")
        print(size, json.dumps(results[str(size)]))
    return results


def main() -> None:
    fixtures = demonstrate()
    outcomes = random_smoke()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUTPUT / "random_smoke.json",
        {
            "command": [sys.executable, *sys.argv],
            "seed_base": SEED,
            "environment_seed": "42 + board size",
            "agent_seed": "142 + board size",
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "dataset": "v1.0 train",
            "fixtures": fixtures,
            "by_size": outcomes,
        },
    )


if __name__ == "__main__":
    main()

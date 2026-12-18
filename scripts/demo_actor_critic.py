"""Print a masked Actor-Critic decision and one complete fixture episode."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from puzzle_pilot.evaluation.inference_artifact import ARTIFACT
from puzzle_pilot.rl import PuzzlePilotEnv, PuzzleSource
from puzzle_pilot.rl.actor_critic_checkpoints import load_pretrained_actor
from puzzle_pilot.rl.actor_critic_diagnostics import OUTPUT, actor_critic_config
from puzzle_pilot.rl.distributions import MaskedCategorical
from puzzle_pilot.training.run_files import write_json

FIXTURE = [[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 2, 1]]


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(4)
    model = load_pretrained_actor(ARTIFACT, actor_critic_config()).eval()
    env = PuzzlePilotEnv(4, source=PuzzleSource.from_fixtures(4, [FIXTURE]), render_mode="ansi")
    observation, info = env.reset(seed=42)
    generator = torch.Generator().manual_seed(42)
    inputs = torch.from_numpy(observation)[None]
    mask = torch.from_numpy(info["action_mask"])[None]
    logits, values = model(inputs)
    dist = MaskedCategorical(logits, mask)
    sampled = model.get_action_and_value(inputs, mask, generator=generator)
    header = {
        "parameters": model.parameter_counts(),
        "parameter_bytes": model.parameter_bytes(),
        "observations": list(inputs.shape),
        "actor_logits": list(logits.shape),
        "critic_values": list(values.shape),
        "probabilities": dist.probabilities[0].tolist(),
        "sampled_action": sampled.actions.item(),
        "greedy_action": dist.greedy().item(),
        "log_probability": sampled.log_probs.item(),
        "entropy": sampled.entropy.item(),
        "untrained_value": sampled.values.item(),
    }
    print(model)
    print(header)
    rows = []
    while True:
        inputs = torch.from_numpy(observation)[None]
        mask = torch.from_numpy(info["action_mask"])[None]
        decision = model.get_action_and_value(inputs, mask, generator=generator)
        board = env.render()
        action = decision.actions.item()
        observation, reward, term, trunc, info = env.step(action)
        successor = 0.0 if term else model.value(torch.from_numpy(observation)[None]).item()
        record = {
            "board": board,
            "selected_action": action,
            "log_probability": decision.log_probs.item(),
            "untrained_value": decision.values.item(),
            "reward": reward,
            "terminated": term,
            "truncated": trunc,
            "next_bootstrap": successor,
        }
        rows.append(record)
        print(board)
        print({key: value for key, value in record.items() if key != "board"})
        if term or trunc:
            break
    print(env.render(), info["board_status"])
    env.close()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUTPUT / "demo.json",
        {
            "command": [sys.executable, *sys.argv],
            "summary": header,
            "steps": rows,
            "outcome": info["board_status"],
            "return": sum(row["reward"] for row in rows),
        },
    )


if __name__ == "__main__":
    main()

"""Compare four objectives from identical weights on the same four minibatches."""

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from puzzle_pilot.rl.ppo_diagnostics import fresh, record, rollout_digest, setup
from puzzle_pilot.rl.ppo_metrics import evaluate, predict
from puzzle_pilot.rl.ppo_optimizer import make_optimizer, parameter_changes, step
from puzzle_pilot.rl.ppo_trainer import minibatches, prepare, rescore


def cosine(losses, model) -> float | None:
    """Unclipped gradients of the two unweighted losses at the same shared parameters."""
    params = model.parameter_groups()["backbone"]

    def gradient(loss):
        return torch.cat(
            [g.flatten() for g in torch.autograd.grad(loss, params, retain_graph=True)]
        )

    a, c = gradient(losses.policy.loss), gradient(losses.value)
    denominator = a.norm() * c.norm()
    return (a.dot(c) / denominator).item() if denominator else None


def main() -> None:
    config = setup()
    trainer = fresh(config)
    buffer = trainer.collect()
    trainer.collector.vector.close()
    data, _ = prepare(buffer, config)
    original = trainer.model.eval().requires_grad_(False)
    reference, _ = predict(original, data, config.minibatch_size)
    before = evaluate(original, data, reference, config)
    batches = minibatches(config, trainer.shuffle)[:4]
    arms = {}
    for name in ("actor", "critic", "head_only", "combined"):
        model = deepcopy(original).train().requires_grad_(True)
        if name == "head_only":
            model.actor.requires_grad_(False)
        optimizer = make_optimizer(model, config)
        history = []
        for indices in batches:
            batch = {k: v[indices] for k, v in data.items()}
            losses = rescore(model, batch, config)
            objective = {
                "actor": losses.policy.loss,
                "critic": losses.value,
                "head_only": losses.value,
                "combined": losses.total,
            }[name]
            alignment = cosine(losses, model) if name != "head_only" else None
            history.append(
                step(model, optimizer, objective, config.max_gradient_norm)
                | {"shared_cosine": alignment}
            )
        after = evaluate(model, data, reference, config)
        changes = parameter_changes(model, original)
        if name == "head_only" and (
            after["max_logit_change"]
            or after["greedy_agreement"] != 1
            or changes["backbone"]
            or changes["actor_head"]
        ):
            raise RuntimeError("Frozen actor changed")
        arms[name] = {"after": after, "change_l2": changes, "history": history}
        print(name, after["exact_kl"], changes)
    record(
        "critic", config, {"before": before, "arms": arms, "rollout_sha256": rollout_digest(buffer)}
    )


if __name__ == "__main__":
    main()
    torch.cuda.empty_cache()

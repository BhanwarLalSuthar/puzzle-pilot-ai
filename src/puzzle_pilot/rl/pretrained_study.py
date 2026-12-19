"""Phase 7F frozen design and runtime invariants."""

from dataclasses import asdict, replace
from hashlib import sha256

import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT, load_artifact

from . import scratch_study as scratch
from . import stabilization
from .ppo_diagnostics import DATASET, SHA, SOURCE, restore_actor_critic
from .scratch_study import SEEDS
from .scratch_study import SizeBuckets as SizeBuckets
from .scratch_study import SuccessTracker as SuccessTracker
from .scratch_study import stream as stream
from .scratch_study import training_sources as training_sources
from .scratch_study import validation_groups as validation_groups

ARMS = ("RL-P1", "RL-P2")
EVALUATIONS = tuple(range(0, 61, 10))
DIAGNOSTICS = (801, 802, 803)


def initialize(seed: int):
    if sha256_file(SOURCE) != SHA:
        raise ValueError("Phase 7C checkpoint changed")
    return restore_actor_critic(SOURCE)


def protocol(dataset: str) -> dict:
    if dataset != DATASET:
        raise ValueError("Wrong development dataset")
    base = scratch.protocol(dataset)
    model = initialize(42)
    mixed = base["runs"]["RL-S1"]
    return base | dict(
        initialization=str(SOURCE),
        source_sha256=SHA,
        reference=model_fingerprint(model.actor),
        validation_cycles=list(EVALUATIONS),
        validation_states=6000,
        diagnostic_seeds=list(DIAGNOSTICS),
        primary="mean paired final greedy RL-P2 minus V2-D",
        secondary=["P1 - V2-D", "P2 - P1", "P1 - S1", "P2 - S1"],
        selection=(
            "max total greedy solves at 60, then total stochastic solves, then "
            "minimum mean KL(V2-D || current) over validation states, then P1. Always seed 42."
        ),
        runs={
            arm: {
                str(seed): mixed[str(seed)]
                | dict(
                    model_config=asdict(model.config),
                    config=asdict(
                        replace(
                            stabilization.config("PPO-B", seed),
                            reference_kl_coefficient=0.1 if arm == "RL-P2" else 0.0,
                            detach_critic=arm == "RL-P2",
                        )
                    ),
                )
                for seed in SEEDS
            }
            for arm in ARMS
        },
    )


@torch.no_grad()
def verify(model, protocol: dict):
    ref = load_artifact(ARTIFACT, "cpu").eval().requires_grad_(False)
    if (
        model_fingerprint(ref) != protocol["reference"]
        or model_fingerprint(model.actor) != protocol["reference"]
        or {p.data_ptr() for p in model.parameters()} & {p.data_ptr() for p in ref.parameters()}
    ):
        raise ValueError("Expected independent V2-D actor")
    probe = torch.linspace(0, 1, 360).reshape(1, 10, 6, 6)
    torch.testing.assert_close(model.actor(probe), ref(probe), rtol=0, atol=0)
    return ref.cuda()


def identity(model, initial: dict) -> dict:
    if initial["greedy"]["summary"]["solved"] != 360:
        raise ValueError("V2-D parity failed")
    return dict(
        source_sha256=SHA,
        groups={
            k: sha256(
                torch.cat([p.detach().flatten() for p in params]).numpy().tobytes()
            ).hexdigest()
            for k, params in model.parameter_groups().items()
        },
    )


def validation(model, valid, groups, *, endpoint: bool) -> dict:
    return scratch.validation(model, valid, groups, endpoint=endpoint, replay=True)


def monitor(row: dict, arm: str, seed: int, reference, protocol: dict) -> None:
    steps = row["minibatches"]
    if (
        model_fingerprint(reference) != protocol["reference"]
        or any(s["post_step_kl"] > 0.02 for s in steps[:-1])
        or row["kl_stop"] != (steps[-1]["post_step_kl"] > 0.02)
        or (not row["kl_stop"] and len(steps) != 64)
    ):
        raise ValueError("Reference or KL stop invariant failed")
    row.update(
        seed=seed,
        arm=arm,
        transitions=2048,
        last_post_step_kl=steps[-1]["post_step_kl"],
        stop_reason="target_kl" if row["kl_stop"] else "epochs",
    )

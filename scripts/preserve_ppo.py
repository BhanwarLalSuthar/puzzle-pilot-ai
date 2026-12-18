"""Freeze Phase 7E.2, verify the archived control and run missing cells sequentially."""

import argparse
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import torch

import stabilize_ppo as runner
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT, load_artifact
from puzzle_pilot.rl import stabilization as study
from puzzle_pilot.rl.environment import DEFAULT_REWARDS
from puzzle_pilot.rl.ppo_diagnostics import PROVENANCE, SOURCE, restore_actor_critic, setup
from puzzle_pilot.rl.puzzle_source import PuzzleSource
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json

ROOT = Path("experiments/phase7e2")
ARMS = {"PPO-B": (0.0, False), "PPO-D": (0.1, False), "PPO-E": (0.0, True), "PPO-F": (0.1, True)}


def config(arm: str, seed: int) -> study.PPOConfig:
    coefficient, detach = ARMS[arm]
    return replace(
        study.config("PPO-B", seed), reference_kl_coefficient=coefficient, detach_critic=detach
    )


def protocol(fingerprint: str) -> dict:
    return study.protocol() | dict(
        settings={a: [asdict(config(a, s)) for s in study.SEEDS] for a in ARMS},
        warmup="disabled",
        rewards=asdict(DEFAULT_REWARDS),
        reference_actor=fingerprint,
        resume="reset",
        overall_regressive_below=0.70,
        contrasts=["D-B", "E-B", "F-B", "F-D-E+B", "each vs V2-D"],
        bootstrap="10000 paired puzzle draws, percentile 95%, all seeds together,"
        " greedy and sampled 6x6 and all-size greedy",
        preference="mean greedy >=84%, overall >=70%, sampled return above V2-D."
        " Otherwise retain V2-D. Development only.",
        critic="initial and final, validation 6x6 complete stochastic episodes seeds 801-803,"
        " all decisions equally weighted, empirical mean comparator, by pre-action depth",
        kl={
            "reference": "current || V2-D on rollout and fixed states",
            "drift": "V2-D || current on fixed states",
            "approx_kl, exact_kl, sampled_kl, post_step_kl": "behavior || current on rollout",
        },
    )


def reuse(seed: int, original, initial: dict) -> None:
    """Check archived inputs and every on-policy boundary before copying the control."""
    folder = runner.ROOT / "PPO-B" / str(seed)
    cfg = read_json(folder / "config.json")
    history = read_json(folder / "history.json")
    rows = history["rows"]
    settings = study.legacy_settings(config("PPO-B", seed))
    first = torch.load(folder / "initial.pt", weights_only=True, map_location="cpu")
    if (
        cfg["arm"] != "PPO-B"
        or cfg["settings"] != settings
        or cfg["groups"] != dict(backbone=1e-5, actor_head=1e-5, critic_head=3e-5)
        or any(cfg[k] != v for k, v in PROVENANCE.items())
        or first["optimizer"]["state"]
        or first["version"] != model_fingerprint(original)
        or any(
            not torch.equal(first["model"][k], v.cpu()) for k, v in original.state_dict().items()
        )
        or rows[0]["policy_version"] != first["version"]
        or rows[0]["validation"] != initial
        or history["resumed"]
        or history["warmup"]["steps"]
        or len(rows) != 11
    ):
        raise ValueError(f"Incompatible control {seed}")
    steps = 0
    for i, row in enumerate(rows[1:], 1):
        v = row["validation"]
        steps += row["optimizer_steps"]
        saved = torch.load(
            folder / ("final.pt" if i == 10 else f"cycle{i}.pt"),
            weights_only=True,
            map_location="cpu",
        )
        if (
            saved["config"] != settings
            or saved["sampling_mode"] != "masked_stochastic"
            or saved["rewards"] != asdict(DEFAULT_REWARDS)
            or saved["policy_version"] != row["policy_version"]
            or saved["optimizer_steps"] != steps
            or saved["rollouts"] != i
            or saved["environment_steps"] != i * 2048
            or row["environment_steps"] != i * 2048
            or row["behavior_version"] != rows[i - 1]["policy_version"]
            or list(map(int, v["stochastic"])) != list(study.EVAL)
            or len(v["greedy"]["6"]) != 100
            or sum(map(len, v["greedy"].values())) != (500 if i == 10 else 100)
        ):
            raise ValueError(f"Incompatible cycle {seed}/{i}")
    dest = ROOT / "PPO-B" / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for f in folder.iterdir():
        if f.is_file():
            target = dest / f.name
            if not target.exists():
                shutil.copyfile(f, target)
            hashes[f.name] = sha256_file(f)
            if sha256_file(target) != hashes[f.name]:
                raise ValueError("Control copy mismatch")
    write_json(dest / "reuse.json", dict(source=str(folder), sha256=hashes))
    print("Verified PPO-B", seed, steps, "updates", flush=True)


def train(audit_only: bool) -> None:
    setup()
    original = restore_actor_critic(SOURCE, "cuda").eval().requires_grad_(False)
    reference = load_artifact(ARTIFACT, "cuda").eval().requires_grad_(False)
    fingerprint = model_fingerprint(reference)
    if (
        fingerprint != model_fingerprint(original.actor)
        or read_json(runner.ROOT / "protocol.json") != study.protocol()
    ):
        raise ValueError("Reference or original protocol mismatch")
    ROOT.mkdir(parents=True, exist_ok=True)
    frozen = ROOT / "protocol.json"
    if not frozen.exists():
        write_json(frozen, protocol(fingerprint))
    if read_json(frozen) != protocol(fingerprint):
        raise ValueError("Protocol changed")
    initial = study.validation(original, True)
    for seed in study.SEEDS:
        reuse(seed, original, initial)
    if audit_only:
        return
    fixed = study.fixed_states(original)
    source = PuzzleSource.from_dataset(6, "train")
    for seed in study.SEEDS:
        if all((ROOT / a / str(seed) / "final.pt").exists() for a in ARMS):
            continue
        configure(seed, "cuda")
        cfg = config("PPO-B", seed)
        fit, f = study.preliminary(original, source, cfg, 3000)
        diag, d = study.preliminary(original, source, cfg, 5000)
        info = dict(fit=f, diagnostic=d)
        control = read_json(ROOT / "PPO-B" / str(seed) / "history.json")
        if any(info[k]["digest"] != control["preliminary"][k]["digest"] for k in info):
            raise ValueError("Preliminary streams changed")
        for arm in ARMS:
            if arm == "PPO-B":
                continue
            runner.run(
                arm,
                seed,
                original,
                fixed,
                source,
                fit,
                diag,
                info,
                root=ROOT,
                settings=config(arm, seed),
                reference=reference,
            )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--diagnose", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.diagnose:
        from puzzle_pilot.rl.preservation_diagnostics import diagnose

        diagnose(ROOT)
    elif not args.report_only:
        train(args.audit_only)
    if args.report_only or args.diagnose:
        from puzzle_pilot.rl.preservation_report import report

        report(ROOT)

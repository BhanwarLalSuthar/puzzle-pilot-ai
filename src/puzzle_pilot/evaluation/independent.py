"""Phase 7G freeze, validation gates and sealed benchmark generation."""

import platform
import random
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import time

import numpy as np
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.rl.pretrained_study import initialize
from puzzle_pilot.rl.pretrained_validation import integrity, validation_groups
from puzzle_pilot.rl.puzzle_source import SIZES, PuzzleSource
from puzzle_pilot.training.run_files import write_json

from .held_out_run import model_fingerprint
from .inference_artifact import (
    ARTIFACT,
    board_inputs,
    export_artifact,
    load_artifact,
    verify_equivalence,
)

OUT = Path("experiments/phase7g")
EXPORT = Path("artifacts/puzzlepilot_rl_p2")
CONFIG = Path("configs/datasets/v1.1_rl_benchmark.json")
CFG = read_json(CONFIG)
ROOT = Path(CFG["output_directory"])
CAND = Path("experiments/phase7f/candidate.json")
SEED = CFG["evaluation"]["rollout_seed"]
PATHS = {
    "V2-D": ARTIFACT / "model.pt",
    "RL-P2": Path("experiments/phase7f/RL-P2/42/final.pt"),
    "RL-P1": Path("experiments/phase7f/RL-P1/42/final.pt"),
    "RL-S1": Path("experiments/phase7e3/RL-S1/42/final.pt"),
}


def require(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def setup():
    torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def protected():
    return {
        p.as_posix(): sha256_file(p)
        for folder in ("datasets", "checkpoints", "experiments", "artifacts")
        for p in Path(folder).rglob("*")
        if p.is_file()
        and not any(q in p.parents for q in (OUT, EXPORT, ROOT))
        and not (folder == "datasets" and "test" in p.parts)
    }


def models():
    c = read_json(CAND)
    require(
        (c["condition"], c["seed"], c["cycle"], c["path"], c["sha256"])
        == ("RL-P2", 42, 60, PATHS["RL-P2"].as_posix(), sha256_file(PATHS["RL-P2"])),
        "Candidate mismatch",
    )
    result = {"V2-D": load_artifact(ARTIFACT)}
    for name, path in list(PATHS.items())[1:]:
        d = torch.load(path, map_location="cpu", weights_only=True)
        m = initialize(42).eval().requires_grad_(False)
        m.load_state_dict(d["model"])
        require(
            d["config"]["seed"] == 42
            and d["rollouts"] == 60
            and model_fingerprint(m) == d["policy_version"],
            name,
        )
        if name == "RL-P2":
            require(d["reference_actor"] == model_fingerprint(result["V2-D"]), "Reference mismatch")
        result[name] = m
    return result


def identities(ms):
    return {
        k: dict(
            path=p.as_posix(),
            sha256=sha256_file(p),
            tensor=model_fingerprint(ms[k]),
            actor_config=asdict((ms[k] if k == "V2-D" else ms[k].actor).config),
        )
        for k, p in PATHS.items()
    }


def development():
    return {
        n: [s.empty_board(i) for i in s.puzzle_indices]
        for n in SIZES
        if (s := PuzzleSource.from_dataset(n, "validation"))
    }


def act(board, a):
    require(board.get_action_mask()[a], "Illegal action")
    board.place_queen(*divmod(int(a), board.size))


def greedy(model, boards):
    boards = [b.copy() for b in boards]
    live = boards
    while live:
        x, mask = board_inputs(live, "cpu")
        actions = model(x).masked_fill(~mask, -torch.inf).argmax(1)
        for b, a in zip(live, actions.tolist(), strict=True):
            act(b, a)
        live = [b for b in live if b.get_action_mask().any()]
    return sum(bool(b.is_solved()) for b in boards)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


@torch.inference_mode()
def freeze():
    start = time()
    setup()
    integrity()
    ms = models()
    ids = identities(ms)
    export_artifact(
        EXPORT,
        ms["RL-P2"].actor,
        ids["RL-P2"],
        """# RL-P2 actor

Phase 7F seed 42 cycle 60. Frozen for independent evaluation. No critic or optimizer.
Use only observable 4 through 8 boards. Greedy placement can reach dead ends.

```python
from pathlib import Path
from puzzle_pilot.evaluation.inference_artifact import load_artifact, greedy_inference
actor = load_artifact(Path("artifacts/puzzlepilot_rl_p2"))
result = greedy_inference(actor, board)
```

Model SHA-256 {model_sha256}
""",
    )
    dev = development()
    parity = {
        d: verify_equivalence(
            ms["RL-P2"].actor.to(d),
            load_artifact(EXPORT, d),
            [b for boards in dev.values() for b in boards[:4]],
            d,
        )
        for d in ("cpu", "cuda")
    }
    ms["RL-P2"].cpu()
    torch.cuda.empty_cache()
    solves = {
        k: sum(greedy(m, boards) for boards in dev.values())
        for k, m in [("V2-D", ms["V2-D"]), ("RL-P2", load_artifact(EXPORT))]
    }
    print(solves, parity, flush=True)
    require(solves == {"V2-D": 360, "RL-P2": 359}, "Validation mismatch")
    OUT.mkdir(exist_ok=False)
    write_json(OUT / "protected.json", protected())
    write_json(OUT / "checkpoint_identities.json", ids)
    write_json(
        OUT / "evaluation_protocol.json",
        dict(
            start=start,
            checkpoints=ids,
            candidate=read_json(CAND),
            export=read_json(EXPORT / "checksums.json"),
            validation=solves,
            parity=parity,
            config=CFG,
            config_sha256=sha256_file(CONFIG),
            protected=sha256_file(OUT / "protected.json"),
            revision=git("rev-parse", "HEAD"),
            status=git("status", "--porcelain"),
            source=sha256_file(Path(__file__)),
            python=platform.python_version(),
            cpu=platform.processor(),
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            command="python -m puzzle_pilot.evaluation.independent",
            primary=(
                "RL-P2 minus V2-D greedy weighted completion, Wilson rates, paired percentile CI"
            ),
            secondary=(
                "Other contrasts vs V2-D, sampled completion, macro, return +/-1, lengths, "
                "dead ends, invalid moves, paired wins losses ties, MC SE within puzzles"
            ),
            exploratory=(
                "By size, >=7, zero and <=1 singleton, high nodes >= train p90, first wrong"
                " depth/rank/mass and forced/singleton availability"
            ),
            threshold=validation_groups()[0],
            states=(
                "One uniform subset per depth of verified solution after rollout archive. "
                "Top1/top3 any hit, mass, entropy, agreement and KL(V2-D||actor), no forced"
                " and no singleton slices"
            ),
            sampling=(
                "CPU FP32 two threads, eval inference, masked argmax once and inverse CDF "
                "T=1, matched Random(derive_seed(714307, fingerprint, trial)) per puzzle, "
                "one draw per depth. Neural trials 0..19 per owner override. Forced and "
                "singleton first row-major with uniform fallback and uniform legal 0..99. "
                "Pair puzzle means before bootstrap."
            ),
            quotas="Phase6A largest remainder lexical, sorted modes",
            resources="development 4/6/8 x 1/32/128 CPU CUDA 5 warmups 30 repeats",
        ),
    )
    print("Frozen", flush=True)


if __name__ == "__main__":
    freeze()

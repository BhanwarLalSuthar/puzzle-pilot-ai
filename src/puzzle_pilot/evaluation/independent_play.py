"""Observable, matched empty-start trials and independent fixed-state predictions."""

import json
from random import Random
from time import perf_counter

import numpy as np
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.training.run_files import write_json

from .baselines import Baseline, Observation, action_support
from .independent import (
    OUT,
    ROOT,
    SEED,
    SIZES,
    act,
    board_inputs,
    identities,
    models,
    require,
    setup,
)


def stream(key: str, trial: int) -> Random:
    return Random(derive_seed(SEED, key, trial))


def pick(p: np.ndarray, u: float) -> int:
    c = p.cumsum(dtype=float)
    return int(c.searchsorted(u * c[-1], side="right"))


def predict(actor, boards):
    x, mask = board_inputs(boards, "cpu")
    return actor(x).masked_fill(~mask, -torch.inf).softmax(1).numpy()


def neural(actor, pool, greedy):
    records = {k: [] for k in pool}
    for trial in range(1 if greedy else 20):
        live = {k: b.copy() for k, b in pool.items()}
        rng = {k: stream(k, trial) for k in pool}
        for k in pool:
            records[k].append([])
        while live:
            probs = predict(actor, list(live.values()))
            for (k, b), p in zip(live.items(), probs, strict=True):
                a = int(p.argmax()) if greedy else pick(p, rng[k].random())
                records[k][-1].append([a, p.tolist()] if greedy else a)
                act(b, a)
            live = {k: b for k, b in live.items() if b.get_action_mask().any()}
    return records


def heuristic(policy, key, board):
    trials = []
    for t in range(100):
        rng = stream(key, t)
        b = board.copy()
        actions = []
        while (support := action_support(policy, Observation.from_board(b))).size:
            a = int(support[int(rng.random() * len(support))])
            actions.append(a)
            b.place_queen(*divmod(a, b.size))
        trials.append(actions)
    return trials


def save(name, data):
    with (OUT / (name + ".json")).open("x", encoding="utf8") as file:
        json.dump(data, file, allow_nan=False, separators=(",", ":"))


def fixed(actors):
    rows = read_json(ROOT / "audit.json")
    for n in SIZES:
        states = []
        boards = []
        for row in rows:
            if row["board_size"] != n:
                continue
            key = row["fingerprint"]
            actions = row["audit"]["solution_action_ids"].copy()
            Random(derive_seed(SEED, "states", key)).shuffle(actions)
            b = PuzzleBoard(row["regions"])
            for depth, a in enumerate(actions):
                states.append(dict(key=key, placed=actions[:depth]))
                boards.append(b.copy())
                act(b, a)
        for name, m in actors.items():
            for i in range(0, len(boards), 128):
                for s, p in zip(states[i : i + 128], predict(m, boards[i : i + 128]), strict=True):
                    s[name] = p.tolist()
        save(f"states-{n}", states)


@torch.inference_mode()
def run():
    setup()
    ms = models()
    ids = identities(ms)
    plan = OUT / "evaluation_protocol.json"
    manifest = ROOT / "manifest.json"
    info = read_json(manifest)
    require(
        read_json(plan)["checkpoints"] == ids
        and info["protocol"] == sha256_file(plan)
        and sha256_file(manifest) == read_json(OUT / "benchmark_manifest.json")["sha256"]
        and all(sha256_file(ROOT / f) == h for f, h in info["files"].items()),
        "Seal mismatch",
    )
    actors = {k: m if k == "V2-D" else m.actor for k, m in ms.items()}
    layouts = read_json(ROOT / "layouts.json")
    pools = [{k: PuzzleBoard(v) for k, v in layouts.items() if len(v) == n} for n in SIZES]
    times = {}
    for name, m in actors.items():
        start = perf_counter()
        for mode in ("greedy", "sampled"):
            save(
                name + "-" + mode,
                {k: v for pool in pools for k, v in neural(m, pool, mode == "greedy").items()},
            )
        times[name] = perf_counter() - start
        print(name, times[name], flush=True)
    for policy in (Baseline.FORCED, Baseline.SINGLETON, Baseline.RANDOM):
        start = perf_counter()
        save(
            policy.value + "-sampled",
            {k: heuristic(policy, k, b) for pool in pools for k, b in pool.items()},
        )
        times[policy.value] = perf_counter() - start
        print(policy, times[policy.value], flush=True)
    fixed(actors)
    require(ids == identities(ms), "Parameters changed")
    write_json(
        OUT / "execution.json",
        dict(seconds=times, before=ids, after=identities(ms), optimizer_updates=0),
    )


if __name__ == "__main__":
    run()

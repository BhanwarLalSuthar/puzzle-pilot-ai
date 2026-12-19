"""Retrospective analysis of sealed action archives. No model calls."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.training.run_files import write_json

from .baselines import Observation, forced_actions, singleton_cells
from .held_out_analysis import _csv
from .independent import CFG, OUT, PATHS, ROOT, SIZES, act, require
from .uncertainty import PuzzleBootstrap, wilson


def options(board):
    obs = Observation.from_board(board)
    return dict(
        forced=bool(forced_actions(obs).size),
        singleton=bool((singleton_cells(obs.regions) & obs.legal_action_mask).any()),
    )


def decision(p, correct):
    probs = np.array(p)
    order = np.argsort(-probs, kind="stable")
    rank = next(i + 1 for i, a in enumerate(order) if a in correct)
    return dict(rank=rank, mass=float(probs[list(correct)].sum()))


def replay(row, actions):
    board = PuzzleBoard(row["regions"])
    remaining = set(row["audit"]["solution_action_ids"])
    first = None
    steps = []
    placed = []
    for depth, (a, p) in enumerate(actions):
        mask = board.get_action_mask()
        require(
            np.isclose(sum(p), 1) and not np.any(np.array(p)[~mask]) and a == np.argmax(p),
            "Invalid greedy trace",
        )
        steps.append(
            dict(
                selected=a,
                placed=placed,
                legal=np.flatnonzero(mask).tolist(),
                probabilities=p,
                status="live",
            )
        )
        if first is None and a not in remaining:
            first = dict(depth=depth, selected=a, **options(board), **decision(p, remaining))
        remaining.discard(a)
        act(board, a)
        placed = placed + [a]
    require(
        not board.get_action_mask().any() and bool(board.is_solved()) == (first is None),
        "Incomplete trace",
    )
    steps.append(dict(selected=None, placed=placed, legal=[], status=board.status.value))
    return dict(size=board.size, regions=row["regions"], steps=steps, first_error=first)


def states(meta):
    groups = defaultdict(list)
    for n in SIZES:
        for s in read_json(OUT / f"states-{n}.json"):
            r = meta[s["key"]]
            board = PuzzleBoard(r["regions"])
            for a in s["placed"]:
                act(board, a)
            choices = options(board)
            correct = set(r["audit"]["solution_action_ids"]) - set(s["placed"])
            q = np.array(s["V2-D"])
            legal = board.get_action_mask()
            for name in PATHS:
                p = np.array(s[name])
                d = decision(p, correct)
                require(np.all(p[legal] > 0) and not p[~legal].any(), "Mask mismatch")
                values = [
                    d["rank"] == 1,
                    d["rank"] <= 3,
                    d["mass"],
                    np.argmax(p) == np.argmax(q),
                    -p[legal] @ np.log(p[legal]),
                    q[legal] @ np.log(q[legal] / p[legal]),
                ]
                for group in ["all", str(n)] + ["no_" + k for k, v in choices.items() if not v]:
                    groups[name, group].append(values)
    return [
        dict(
            model=k,
            group=g,
            count=len(v),
            top1_hits=int(sum(x[0] for x in v)),
            top3_hits=int(sum(x[1] for x in v)),
            **dict(
                zip(
                    ["top1", "top3", "mass", "agreement", "entropy", "kl"],
                    np.mean(v, axis=0),
                    strict=True,
                )
            ),
        )
        for (k, g), v in groups.items()
    ]


def subsets(meta, threshold):
    groups = defaultdict(dict)
    for key, r in meta.items():
        n = r["board_size"]
        for g, include in {
            "all": True,
            str(n): True,
            "large": n >= 7,
            "zero": r["singleton_regions"] == 0,
            "low": r["singleton_regions"] <= 1,
            "high": r["solver_statistics"]["nodes_visited"] >= threshold,
        }.items():
            if include:
                groups[g][key] = n
    return groups


def summarize(name, mode, group, sizes, outcomes):
    data = np.array([outcomes[k] for k in sizes])
    won = data[:, :, 0]
    count = int(won.sum())
    total = won.size
    rates = won.mean(1)
    return dict(
        model=name,
        mode=mode,
        group=group,
        puzzles=len(data),
        solves=count,
        trials=total,
        rate=count / total,
        macro=mean(
            mean(rates[i] for i, n in enumerate(sizes.values()) if n == size)
            for size in set(sizes.values())
        ),
        wilson=wilson(count, total) if mode == "greedy" else None,
        mc_se=float(np.sqrt(won.var(1, ddof=1).sum() / won.shape[1]) / len(data))
        if mode == "sampled"
        else None,
        mean_return=2 * count / total - 1,
        dead_ends=total - count,
        dead_rate=1 - count / total,
        invalid=0,
        invalid_rate=0,
        mean_length=float(data[:, :, 1].mean()),
    )


def contrast(boot, one, two):
    def rates(data):
        return {k: mean(t[0] for t in data[k]) for k in boot.ids}

    result = boot.paired(rates(one), rates(two))
    result.pop("pairs")
    return result


def verify_sampled(regions: list, trials: list[list[int]]) -> None:
    """Reject any illegal or unfinished archived episode before counting solves."""
    empty = PuzzleBoard(regions)
    for trial in trials:
        board = empty.copy()
        for action in trial:
            board.place_queen(*divmod(action, board.size))
        require(not board.get_action_mask().any(), "Incomplete sampled episode")
        require(bool(board.is_solved()) == (len(trial) == board.size), "Outcome mismatch")


def analyze():
    run = read_json(OUT / "execution.json")
    require(run["before"] == run["after"], "Model drift")
    meta = {r["fingerprint"]: r for r in read_json(ROOT / "audit.json")}
    groups = subsets(meta, read_json(OUT / "evaluation_protocol.json")["threshold"])
    summary = []
    csv = []
    traces = defaultdict(dict)
    errors = defaultdict(dict)
    uncertainty = []
    for mode in ("greedy", "sampled"):
        data = {}
        for name in list(PATHS) + (["forced", "singleton", "random"] if mode == "sampled" else []):
            raw = read_json(OUT / f"{name}-{mode}.json")
            require(raw.keys() == meta.keys(), "Missing puzzles")
            outcomes = {}
            for k, trials in raw.items():
                n = meta[k]["board_size"]
                require(
                    len(trials) == (1 if mode == "greedy" else 20 if name in PATHS else 100),
                    "Wrong trials",
                )
                if mode == "greedy":
                    trace = replay(meta[k], trials[0])
                    if trace["first_error"]:
                        errors[name][k] = trace["first_error"]
                    if name in ("V2-D", "RL-P2"):
                        traces[k][name] = trace
                else:
                    verify_sampled(meta[k]["regions"], trials)
                outcomes[k] = [(int(len(t) == n), len(t)) for t in trials]
                csv.append(
                    dict(
                        key=k,
                        size=n,
                        model=name,
                        mode=mode,
                        trials=len(trials),
                        solves=sum(x for x, _ in outcomes[k]),
                        placements=sum(y for _, y in outcomes[k]),
                    )
                )
            data[name] = outcomes
            for g, sizes in groups.items():
                summary.append(summarize(name, mode, g, sizes, outcomes))
        for g, sizes in groups.items():
            boot = PuzzleBootstrap(sizes, seed=CFG["evaluation"]["bootstrap_seed"])
            for name in data:
                if name == "V2-D":
                    continue
                uncertainty.append(
                    dict(model=name, mode=mode, group=g, **contrast(boot, data[name], data["V2-D"]))
                )
    for key, pair in traces.items():
        pair["category"] = {
            (True, True): "Both solved",
            (False, False): "Both failed",
            (True, False): "V2-D only",
            (False, True): "RL-P2 only",
        }[tuple(key not in errors[k] for k in ("V2-D", "RL-P2"))]
    failures = {
        k: dict(
            count=len(v),
            **{
                field: mean(float(x[field]) for x in v.values())
                for field in ("depth", "rank", "mass", "forced", "singleton")
            },
        )
        for k, v in errors.items()
    }
    result = dict(
        summary=summary,
        states=states(meta),
        matrix=Counter(t["category"] for t in traces.values()),
        failures=failures,
    )
    _csv(OUT / "per_puzzle_results.csv", csv)
    _csv(OUT / "summary.csv", summary)
    for file, content in [
        ("uncertainty", uncertainty),
        ("comparison", result),
        ("failure_analysis", errors),
        ("replays", traces),
    ]:
        write_json(OUT / (file + ".json"), content)
    print(result["matrix"])


if __name__ == "__main__":
    analyze()

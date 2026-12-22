"""Independent Phase 10E replay, Python solver parity and latency summaries."""

import csv
import io
import json
import zipfile
from collections import Counter
from itertools import permutations

import numpy as np

from browser_fixtures import restore
from export_browser_models import identity
from puzzle_pilot.search.actors import Actors, live_steps
from puzzle_pilot.solvers import BacktrackingSolver
from score_browser_vision import exact
from verify_browser_search import (
    ACTORS,
    EXT,
    FIXTURES,
    MODES,
    OUT,
    ROOT,
    digest,
    fixtures,
    read,
    save,
)


def replay(board, result):
    current = board.copy()
    original = board.queens
    if not result["verified"]:
        return (
            not result["placements"]
            and not result["finalQueens"]
            and result["status"] not in ("SOLVED", "ALREADY_SOLVED")
        )
    if result["status"] not in ("SOLVED", "ALREADY_SOLVED"):
        return False
    for i, p in enumerate(result["placements"], 1):
        r, c = divmod(p["action"], board.size)
        if (p["order"], p["row"], p["col"]) != (i, r, c) or not current.get_action_mask()[
            p["action"]
        ]:
            return False
        current.place_queen(r, c)
    return (
        current.is_solved()
        and current.queens[original].all()
        and np.argwhere(current.queens).tolist() == result["finalQueens"]
        and np.argwhere(original).tolist() == result["existingQueens"]
    )


def distribution(values):
    a = list(values)
    if not a:
        return None
    median, p95 = np.percentile(a, [50, 95])
    return dict(n=len(a), median=float(median), p95=float(p95), max=max(a))


def images(evidence):
    labels = {r["id"]: r for r in read(OUT / "manifest.json")["rows"]}
    records = [json.loads(line) for line in (OUT / "images.jsonl").open()]
    assert len({r["requestId"] for r in records}) == len(records) == 660
    assert Counter((r["id"], r["solver"]) for r in records) == Counter(
        (i, s) for i in labels for s in MODES
    )
    folder = OUT / "representative_solutions"
    folder.mkdir(exist_ok=True)
    scored = []
    examples = set()
    for r in records:
        label = labels[r["id"]]
        o = r["observation"]
        accepted = o["status"] == "RECOGNIZED"
        correct = accepted and exact(label, o["regions"], o["queens"], o["notes"])
        board = restore(
            dict(regions=label["regions"], queens=np.flatnonzero(label["queens"]).tolist())
        )
        valid = replay(board, r)
        if r["verified"]:
            valid = valid and correct
            for p in r["placements"]:
                i = p["action"]
                cell = o["grid"]["cells"][i]
                left, t, right, b = label["boards"][0]["cells"][i]
                valid = valid and left < cell["x"] < right and t < cell["y"] < b
        scored.append(
            dict(
                id=r["id"],
                size=label["size"],
                state=label["state"],
                positive=label["positive"],
                mode=r["solver"],
                status=r["status"],
                reason=r["reason"],
                accepted=accepted,
                exact=correct,
                verified=r["verified"],
                valid=bool(valid),
                **r["stats"],
                **{k + "_ms": v for k, v in r["timing"].items()},
                roundtrip_ms=r["roundTrip"],
            )
        )
        key = (r["solver"], r["status"])
        if key not in examples and (label["state"] == "partial" or not r["verified"]):
            save("representative_solutions/" + "-".join(key) + ".json", r)
            examples.add(key)
    with (OUT / "per_fixture_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scored[0])
        writer.writeheader()
        writer.writerows(scored)
    summary = {}
    perf = {}
    for mode in MODES:
        all_rows = [r for r in scored if r["mode"] == mode]
        rows = [r for r in all_rows if r["positive"]]
        negative = [r for r in all_rows if not r["positive"]]
        summary[mode] = dict(
            status=Counter(r["status"] for r in rows),
            accepted=sum(r["accepted"] for r in rows),
            exact=sum(r["exact"] for r in rows),
            invalid=sum(not r["valid"] for r in all_rows),
            verified=sum(r["verified"] for r in rows),
            partial_verified=sum(r["verified"] and r["state"] == "partial" for r in rows),
            negatives=Counter(r["status"] for r in negative),
        )
        perf[mode] = dict(
            cold=evidence["cold"][mode],
            warm={
                key: distribution(r[key] for r in rows) for key in rows[0] if key.endswith("_ms")
            },
            forward_ms=distribution(
                d["forwardMs"]
                for r in records
                if r["solver"] == mode and labels[r["id"]]["positive"]
                for d in r["decisions"]
                if "forwardMs" in d
            ),
            counts={
                k: sum(r[k] for r in rows)
                for k in ("expanded", "evaluations", "backtracks", "generated", "prunes", "ranked")
            },
            verified_ms=distribution(r["total_ms"] for r in rows if r["verified"]),
            unsuccessful_ms=distribution(r["total_ms"] for r in rows if not r["verified"]),
        )
    save("performance.json", dict(modes=perf, memory=evidence["memory"]))
    evidence["scoring"] = summary
    save("offline_verification.json", evidence)
    print(summary, flush=True)
    assert all(r["valid"] and r["accepted"] == r["exact"] for r in scored)
    assert all(r["positive"] or r["status"] == "RECOGNITION_REJECTED" for r in scored)


def draws(seed=42):
    """Reproduce the browser's uniform stream only for the inverse-CDF diagnostic."""
    mask = 2**32 - 1
    x = (seed + 0x9E3779B9) & mask
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & mask
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & mask
    x = (x ^ (x >> 16)) or 1
    while True:
        x ^= (x << 13) & mask
        x ^= x >> 17
        x ^= (x << 5) & mask
        yield x / 2**32


def compare(row, r, actors):
    board = restore(row)
    original = board.queens.copy()
    mode = r["solver"]
    live = mode.endswith("greedy") or mode == "rl-sampled"
    decisions = r["decisions"]
    actions = [p["action"] for p in r["placements"]]
    assert replay(board, r) and not r["traceTruncated"]
    assert (
        sorted(row["queens"]) == r["initial"]["queens"]
        and row["regions"] == r["initial"]["regions"]
    )
    expected = []
    ranks = []
    stats = dict(expanded=0, generated=0, backtracks=0, prunes=0, evaluations=0)
    if board.is_solved():
        status = "ALREADY_SOLVED"
    elif board.is_dead_end():
        status = "OBSERVABLE_DEAD_END"
    elif live:
        work = board.copy()
        for a, ranking, _ in live_steps(work, actors.solver(mode)):
            ranks.append((expected.copy(), ranking))
            expected.append(a)
        status = "SOLVED" if work.is_solved() else "POLICY_DEAD_END"
        stats["evaluations"] = len(expected)
    else:
        solver = actors.solver(mode)
        found = solver(board) if mode == "classical" else solver.plan(board, {})
        status = found.status.value
        expected = list(found.actions)
        stats = {k: getattr(found.stats, "pruned" if k == "prunes" else k) for k in stats}
        ranks = [(list(e.path), e.ranking) for e in found.trace if e.kind == "rank"]
    assert np.array_equal(original, board.queens)
    sampled = mode == "rl-sampled"
    stream = draws()
    trajectory = []
    max_error = 0.0
    min_gap = None
    for i, d in enumerate(decisions):
        position = restore(dict(regions=row["regions"], queens=row["queens"] + d["path"]))
        if live:
            assert d["path"] == trajectory
            trajectory.append(d["action"])
        else:
            selected, cols = BacktrackingSolver().choose_row(position, position.regions)
            assert d["row"] == selected
            if mode == "classical":
                assert d["candidates"] == [selected * board.size + c for c in cols]
                continue
        if sampled:
            _, ranking, _ = actors.solver(mode).decide(position, None)
        else:
            path, ranking = ranks[i]
            assert path == d["path"]
        mask = position.get_action_mask()
        assert mask.tolist() == d["mask"]
        probs = np.zeros(len(mask))
        for candidate in ranking:
            probs[candidate.action] = candidate.probability
        max_error = max(max_error, float(np.max(np.abs(probs - d["probabilities"]))))
        assert not np.any(np.array(d["probabilities"])[~mask])
        order = [c for c in ranking if live or c.action // board.size == selected]
        if len(order) > 1:
            gap = min(a.logit - b.logit for a, b in zip(order, order[1:], strict=False))
            min_gap = gap if min_gap is None else min(min_gap, gap)
        if not live:
            assert [c.action for c in order] == d["candidates"], (
                row["puzzle"],
                mode,
                d["path"],
                min_gap,
            )
        if sampled:
            logits = np.array([d.logit for d in sorted(ranking, key=lambda d: d.action)])
            weights = np.exp(logits - logits.max())
            chosen = np.searchsorted(np.cumsum(weights / weights.sum()), next(stream), side="right")
            assert d["action"] == np.flatnonzero(mask)[chosen]
    assert max_error < 1e-5
    if live:
        assert r["stats"]["evaluations"] == len(trajectory)
        for a in trajectory:
            board.place_queen(*divmod(a, board.size))
        assert board.is_solved() or board.is_dead_end()
        assert board.is_solved() == r["verified"]
        assert actions == (trajectory if r["verified"] else [])
    if not sampled:
        assert all(r["stats"][k] == v for k, v in stats.items())
        assert status == r["status"] and expected == (trajectory if live else actions)
        if mode.endswith("hybrid"):
            assert len(decisions) == len(ranks)
    return dict(
        kind=row["kind"],
        puzzle=row["puzzle"],
        mode=mode,
        status=r["status"],
        python=status,
        decisions=len(decisions),
        expected=expected,
        observed=trajectory if live else actions,
        stats=r["stats"],
        max_probability_error=max_error,
        min_gap=min_gap,
    )


def parity():
    actors = Actors()
    exports = read(ROOT / "experiments/phase10c/export_manifest.json")["models"]
    for name in ACTORS:
        assert identity(name)[1] == exports[name]["source"]
        assert digest(EXT / "models" / (name + ".onnx")) == exports[name]["sha256"]
    results = []
    special = {}
    with (OUT / "boards.jsonl").open() as f:
        for row, line in zip(fixtures(), f, strict=True):
            batch = json.loads(line)
            assert [r["solver"] for r in batch] == MODES
            board = restore(row)
            if row["kind"] in ("multi", "unsolvable", "blocked", "dead", "single", "solved"):
                count = sum(
                    all(
                        i * board.size + col in row["queens"] or not board.queens[i].any()
                        for i, col in enumerate(cols)
                    )
                    and all(abs(a - b) > 1 for a, b in zip(cols, cols[1:], strict=False))
                    and len({row["regions"][i][col] for i, col in enumerate(cols)}) == board.size
                    for cols in permutations(range(board.size))
                )
                assert count == {"multi": 2, "solved": 1, "single": 1}.get(row["kind"], 0)
                special[row["kind"] + str(board.size)] = count
            results.extend(compare(row, r, actors) for r in batch)
    summary = {}
    for mode in MODES:
        data = [r for r in results if r["mode"] == mode]
        summary[mode] = dict(
            inputs=len(data),
            decisions=sum(r["decisions"] for r in data),
            trajectories_equal=sum(r["observed"] == r["expected"] for r in data),
            status_equal=sum(r["status"] == r["python"] for r in data),
            outcomes=Counter(r["status"] for r in data),
            python=Counter(r["python"] for r in data),
            backtracking=sum(r["stats"]["backtracks"] > 0 for r in data),
            min_gap=min((r["min_gap"] for r in data if r["min_gap"] is not None), default=None),
            max_probability_error=max(r["max_probability_error"] for r in data),
        )
    save(
        "solver_parity.json",
        dict(summary=summary, solutions=special, models=exports, results=results),
    )
    print(summary)


def bundle(build):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for key in sorted(build):
            assert digest(EXT / key) == build[key]
            z.write(EXT / key, key)
    old = read(ROOT / "experiments/phase10d/bundle_sizes.json")
    sizes = {key: (EXT / key).stat().st_size for key in build}
    duplicates = [key for key, count in Counter(build.values()).items() if count > 1]
    save(
        "bundle_sizes.json",
        dict(
            files=sizes,
            total_bytes=sum(sizes.values()),
            zip_bytes=archive.tell(),
            delta=sum(sizes.values()) - old["total_bytes"],
            zip_delta=archive.tell() - old["zip_bytes"],
            duplicate_hashes=duplicates,
        ),
    )
    assert not duplicates and sum(k.endswith(".wasm") for k in sizes) == 1
    assert sum(k.endswith(".onnx") for k in sizes) == 2


if __name__ == "__main__":
    evidence = read(OUT / "offline_verification.json")
    assert (
        digest(OUT / "manifest.json") == evidence["manifest"]
        and digest(FIXTURES) == evidence["fixtures"]
    )
    build = evidence["build"]
    if (OUT / "controls.json").exists():
        final = read(OUT / "controls.json")["build"]
        assert final.keys() == build.keys()
        assert all(final[k] == v for k, v in build.items() if k != "diagnostic.js")
        build = final
    bundle(build)
    images(evidence)
    parity()

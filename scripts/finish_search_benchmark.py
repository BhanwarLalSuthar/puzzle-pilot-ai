"""Complete Phase 7H.2 after development-only selection has been frozen."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict
from time import perf_counter

import torch

from benchmark_search import OUT, collect, content_hashes, frozen, peak_mib, publish, warm
from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import _times
from puzzle_pilot.evaluation.search_benchmark import (
    configurations,
    latency,
    measure,
    paired,
    summarize,
)
from puzzle_pilot.evaluation.search_pool import ROOT, build_pool, prior_identities, verify_pool
from puzzle_pilot.generation import PuzzleGenerator
from puzzle_pilot.generation.benchmark import STRATEGIES
from puzzle_pilot.search import Policy
from puzzle_pilot.training.run_files import write_json


def cold_rank(name, device):
    """Time the first model ranking in a fresh interpreter after loading weights."""
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    actor = Policy.load(name, device)
    obs = encode_state(PuzzleBoard(json.load(sys.stdin)))
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    actor.rank_batch([obs])
    if device == "cuda":
        torch.cuda.synchronize()
    print((perf_counter() - start) * 1000)


def resource_measurements(boards, policies, settings):
    subset = {
        n: [b for _, b in sorted(boards.items()) if b.size == n][: settings["indices_per_size"]]
        for n in {b.size for b in boards.values()}
    }
    cache = []
    for name, spec in configurations().items():
        if name.split()[-1] not in settings["cache_strategies"]:
            continue
        for n, group in sorted(subset.items()):
            on, off = [], []
            for index, board in enumerate(group):
                for trial in range(settings["cache_repeats"]):
                    for enabled in (True, False) if (index + trial) % 2 == 0 else (False, True):
                        row, _ = measure(board, spec, policies, seconds=None, cache=enabled)
                        (on if enabled else off).append(row)
            if [(r["status"], r["actions"]) for r in on] != [
                (r["status"], r["actions"]) for r in off
            ]:
                raise ValueError("Cache changed deterministic search outcomes")
            cache.append(
                dict(
                    strategy=name,
                    size=n,
                    on=summarize([r | {"size": n} for r in on]),
                    off=summarize([r | {"size": n} for r in off]),
                )
            )

    device_rows, cold_rows = [], []
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        for name, resident in policies.items():
            board = subset[settings["sizes"][0]][0]
            cold = [
                float(
                    subprocess.run(
                        [sys.executable, __file__, name, device],
                        input=json.dumps(board.regions.tolist()),
                        capture_output=True,
                        text=True,
                        check=True,
                        timeout=60,
                    ).stdout.strip()
                )
                for _ in range(settings["cache_repeats"])
            ]
            cold_rows.append(
                dict(
                    device=device,
                    model=name,
                    size=board.size,
                    batch=1,
                    samples_ms=cold,
                    **latency(cold),
                )
            )
            actor = (
                resident
                if device == "cpu"
                else Policy(
                    name,
                    deepcopy(resident.model).to(device),
                    device,
                )
            )
            for size in settings["sizes"]:
                group = subset[size]
                observations = [encode_state(b) for b in group]
                for width in settings["batches"]:
                    batch = [observations[i % len(observations)] for i in range(width)]
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    start = perf_counter()
                    actor.rank_batch(batch)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    first = (perf_counter() - start) * 1000
                    warm_times = _times(
                        lambda actor=actor, batch=batch: actor.rank_batch(batch),
                        device,
                        settings["warmups"],
                        settings["repeats"],
                    )
                    device_rows.append(
                        dict(
                            device=device,
                            model=name,
                            size=size,
                            batch=width,
                            first_call_ms=first,
                            **warm_times,
                            median_ms_per_state=warm_times["median_ms"] / width,
                            allocated_mib=torch.cuda.max_memory_allocated() / 2**20
                            if device == "cuda"
                            else None,
                            reserved_mib=torch.cuda.max_memory_reserved() / 2**20
                            if device == "cuda"
                            else None,
                        )
                    )
            if device == "cuda":
                del actor
                torch.cuda.empty_cache()
        print(f"Resource measurements complete on {device}", flush=True)
    return dict(
        settings=settings,
        cache=cache,
        inference=device_rows,
        cold_inference=cold_rows,
        cache_attempts_per_row=2 * settings["indices_per_size"] * settings["cache_repeats"],
        cold_definition=(
            "Shape samples use resident actors. Fresh-process samples time the first ranking "
            "after loading; they exclude interpreter startup, encoding and weight loading."
        ),
        process_peak_mib=peak_mib(),
    )


def larger(settings, excluded, policies, candidate):
    groups = []
    for n in settings["sizes"]:
        batch = PuzzleGenerator(
            derive_seed(settings["seed"], n), **STRATEGIES[settings["mode"]]
        ).generate_batch(
            settings["count"],
            size=n,
            max_attempts=settings["attempts"],
            max_seconds=settings["seconds"],
            exclude_fingerprints=excluded,
        )
        layouts = {p.metrics.fingerprint: p.board.regions.tolist() for p in batch.puzzles}
        boards = verify_pool(layouts, excluded)
        names = list(
            dict.fromkeys(
                [
                    "classical",
                    candidate["selection"]["B"]["strategy"],
                    candidate["selection"]["C"]["strategy"],
                ]
            )
        )
        groups.append(
            dict(
                size=n,
                requested=settings["count"],
                stop=batch.stop_reason,
                generation=asdict(batch.stats),
                results={
                    name: summarize(
                        [
                            measure(board, configurations()[name], policies)[0] | {"size": n}
                            for board in boards.values()
                        ]
                    )
                    for name in names
                    if boards
                },
            )
        )
        print(f"Exploratory {n}x{n}: {len(boards)}/{settings['count']} accepted", flush=True)
    return groups


def replays(boards, policies, runs, candidate):
    choice = candidate["selection"]["B"]["strategy"]
    source = runs["cpu"][choice]["rows"]
    examples = []
    for n in (6, 8):
        eligible = [r for r in source if r["size"] == n and r["verified"]]
        row = next((r for r in eligible if r["backtracks"]), eligible[0])
        key = row["puzzle"]
        board = boards[key]
        for name in ("classical", choice):
            obs, events = measure(board, configurations()[name], policies, seconds=None, trace=True)
            if not obs["verified"]:
                raise RuntimeError("Representative solution failed verification")
            examples.append(
                dict(
                    puzzle=key,
                    size=n,
                    regions=board.regions.tolist(),
                    strategy=name,
                    events=[asdict(event) for event in events],
                    result=obs,
                )
            )
    return examples


def stored(name, generate):
    path = OUT / f"{name}.json"
    if not path.exists():
        write_json(path, generate())
    return read_json(path)


def row_groups(runs):
    return {name: run["rows"] for name, run in runs.items()}


def finish(start, initial, boards, policies, plan, development, development_summary, candidate):
    from puzzle_pilot.evaluation.search_benchmark_report import make_report

    candidate_path = OUT / "deployment_candidate.json"
    excluded = prior_identities()
    if not set(boards).issubset(excluded):
        raise ValueError("Development identities missing from historical exclusion")
    if any(
        sha256_file(ROOT.parent.parent / filename) != expected
        for filename, expected in plan["independent"]["inventory_sha256"].items()
    ):
        raise ValueError("Historical inventory differs from protocol")
    fresh = build_pool(plan["independent"]["generation"], excluded, sha256_file(candidate_path))
    warm(fresh, policies)
    independent = collect(
        "independent", "cpu", fresh, candidate["independent"], policies, candidate
    )
    independent_summary = publish("independent", {"cpu": independent})
    frozen(
        ROOT / "consumed.json",
        dict(
            dataset_sha256=sha256_file(ROOT / "manifest.json"),
            deployment_sha256=sha256_file(candidate_path),
            results_sha256=sha256_file(OUT / "independent_results.csv"),
            rule="Closed to tuning, selection and training",
        ),
    )
    resources = stored(
        "resource_measurements", lambda: resource_measurements(boards, policies, plan["resources"])
    )
    exploratory = stored(
        "larger_boards", lambda: larger(plan["larger"], excluded | set(fresh), policies, candidate)
    )
    intervals = stored(
        "uncertainty",
        lambda: dict(
            resamples=plan["statistics"]["resamples"],
            development={
                mode: paired(
                    row_groups(development[mode]),
                    plan["statistics"]["development_pairs"],
                    plan["seeds"]["bootstrap"],
                )
                for mode in ("cpu", "count")
            },
            independent=paired(
                row_groups(independent),
                [(name, "classical") for name in independent if name != "classical"]
                + [("RL-P2 greedy", "V2-D greedy")],
                plan["seeds"]["bootstrap"],
            ),
        ),
    )
    traces = stored("replays", lambda: replays(boards, policies, development, candidate))
    make_report(
        OUT,
        development_summary,
        independent_summary,
        candidate,
        resources,
        intervals,
        traces,
        exploratory,
    )
    current = content_hashes()
    fingerprints = {name: model_fingerprint(actor.model) for name, actor in policies.items()}
    if current != initial or fingerprints != {
        name: record["tensor_sha256"] for name, record in plan["exports"].items()
    }:
        raise RuntimeError("Protected artifacts or resident actor tensors changed")
    write_json(
        OUT / "integrity.json",
        dict(
            historical_files=len(current),
            historical_inventory_sha256=sha256_file(OUT / "protected_before.json"),
            content_hashed=sum(isinstance(v, str) for v in current.values()),
            metadata_only=sum(isinstance(v, dict) for v in current.values()),
            historical_unchanged=True,
            tensors_after=fingerprints,
            exclusions=len(excluded),
            prior_inventories=plan["independent"]["inventory_sha256"],
            manifest_sha256=sha256_file(ROOT / "manifest.json"),
            consumed_sha256=sha256_file(ROOT / "consumed.json"),
            elapsed_in_current_process_seconds=perf_counter() - start,
            process_peak_mib=peak_mib(),
            development_wall_seconds={
                mode: sum(s["wall_seconds"] for s in values.values())
                for mode, values in development_summary.items()
            },
            independent_wall_seconds=sum(
                s["wall_seconds"] for s in independent_summary["cpu"].values()
            ),
            output_sha256={
                p.name: sha256_file(p)
                for p in sorted(OUT.iterdir())
                if p.is_file() and p.name not in (".run.lock", "integrity.json")
            },
        ),
    )
    print(f"Completed Phase 7H.2 in {perf_counter() - start:.1f} s this invocation", flush=True)


if __name__ == "__main__":
    cold_rank(*sys.argv[1:])

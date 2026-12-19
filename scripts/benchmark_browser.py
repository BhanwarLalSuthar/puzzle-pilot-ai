"""Freeze and run the matched Phase 8C Chrome study. Rerun to resume."""

import platform
import random
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from playwright.sync_api import Browser, Error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puzzle_pilot.api.game import EXCLUDED  # noqa: E402
from puzzle_pilot.automation.browser import (  # noqa: E402
    BrowserOptions,
    browser_error,
    elapsed_ms,
    isolated_page,
    launch,
)
from puzzle_pilot.automation.neural import PROFILE, Actors  # noqa: E402
from puzzle_pilot.automation.result import EpisodeResult  # noqa: E402
from puzzle_pilot.automation.runner import run_episode  # noqa: E402
from puzzle_pilot.automation.schedule import PAIRS, inventory, schedule  # noqa: E402
from puzzle_pilot.data.integrity import sha256_file  # noqa: E402
from puzzle_pilot.data.storage import read_json  # noqa: E402
from puzzle_pilot.evaluation.held_out_run import model_fingerprint  # noqa: E402
from puzzle_pilot.search.policy import EXPORTS  # noqa: E402
from puzzle_pilot.training.run_files import run_lock, write_json  # noqa: E402
from smoke_neural_search import peak_mib  # noqa: E402

OUT = ROOT / "experiments/phase8c"
OPTIONS = BrowserOptions()
SEED = 83001


def freeze(path: Path, value: object) -> str:
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Incompatible frozen input {path}")
    else:
        write_json(path, value)
    return sha256_file(path)


def identities(actors: Actors) -> dict:
    result = {}
    for name, (folder, digest) in EXPORTS.items():
        policy = actors.load(name)
        directory = ROOT / "artifacts" / folder
        result[name] = dict(
            checksums_sha256=digest,
            weights=sha256_file(directory / "model.pt"),
            tensor=model_fingerprint(policy.model),
            parameters=sum(p.numel() for p in policy.model.parameters()),
            config=read_json(directory / "model_config.json"),
            schema=read_json(directory / "feature_schema.json"),
        )
    return result


def protocol(browser: Browser, actors: Actors) -> tuple[dict, list[dict]]:
    history = OUT.parent / "phase8b/benchmark.json"
    previous = {r["fingerprint"] for r in read_json(history)["episodes"]}
    puzzles = inventory(previous)
    source = {
        p.relative_to(ROOT).as_posix(): sha256_file(p)
        for p in [
            Path(__file__).resolve(),
            PROFILE,
            ROOT / "web/package-lock.json",
            *sorted((ROOT / "src").rglob("*.py")),
            *sorted((ROOT / "web/src").rglob("*")),
        ]
        if p.is_file()
    }
    return dict(
        inventory_sha256=freeze(OUT / "puzzle_inventory.json", puzzles),
        history_sha256=sha256_file(history),
        previous_layouts=len(previous),
        excluded=len(EXCLUDED),
        exclusions_sha256=sha256_file(ROOT / "src/puzzle_pilot/api/excluded.txt"),
        selection="First 20 unseen seeded app layouts per size from 83000",
        jobs=schedule(puzzles),
        global_seed=SEED,
        temperature=1.0,
        sampling="Independent NumPy PCG64 reset per trial, descending masked score order",
        bootstrap=dict(
            seed=83002,
            resamples=10000,
            pairs=PAIRS,
            unit="Mean within puzzle, paired by fingerprint, stratified by size, 95%",
        ),
        endpoint="Verified dialog and solved board per attempt, retain failures",
        timing="All and solved separately, median and nearest rank p95, ms after context",
        fallback=False,
        models=identities(actors),
        profile=read_json(PROFILE),
        options=asdict(OPTIONS),
        browser=browser.version,
        python=platform.python_version(),
        system=platform.platform(),
        cpu=platform.processor(),
        device=actors.device,
        threads=torch.get_num_threads(),
        packages={
            name: version(name) for name in ("numpy", "torch", "playwright", "fastapi", "uvicorn")
        },
        command=[sys.executable, *sys.argv],
        source=source,
    ), puzzles


def attempt(browser: Browser, actors: Actors, job: dict, puzzle: dict, capture: bool) -> dict:
    solver = actors.solver(job["mode"], job["sampling_seed"] or 42)
    result = EpisodeResult(
        puzzle["size"],
        puzzle["seed"],
        episode_id=job["episode_id"],
        mode=job["mode"],
        sampling_seed=job["sampling_seed"],
    )
    started = perf_counter()
    try:
        with isolated_page(browser, OPTIONS) as page:
            result.context_ms = elapsed_ms(started)
            run_episode(
                page,
                OPTIONS,
                solver,
                result,
                OUT,
                job["episode_id"],
                expected_layout=puzzle,
                detailed=True,
            )
            if capture:
                path = OUT / "screenshots" / (result.episode_id + "-" + result.outcome + ".png")
                try:
                    page.screenshot(path=path)
                    result.artifacts.append(str(path))
                except (OSError, Error) as exc:
                    result.artifact_errors.append(str(exc))
    except Error as exc:
        failure = browser_error(exc)
        result.outcome, result.detail = failure.outcome, str(failure)
    return result.as_dict() | dict(
        peak_process_mib=peak_mib(), cuda_allocated_mib=None, wall_ms=elapsed_ms(started)
    )


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    started = perf_counter()
    actors = Actors()
    with launch(OPTIONS) as browser:
        design, puzzles = protocol(browser, actors)
        digest = freeze(OUT / "protocol.json", design)
        print(
            f"Frozen {len(puzzles)} puzzles, {len(design['jobs'])} episodes | {digest}", flush=True
        )
        progress = OUT / "progress"
        progress.mkdir(exist_ok=True)
        (OUT / "screenshots").mkdir(exist_ok=True)
        rows = []
        fresh = 0
        matrix = perf_counter()
        for i, job in enumerate(design["jobs"], 1):
            path = progress / (job["episode_id"] + ".json")
            puzzle = puzzles[job["slot"]]
            if path.exists():
                saved = read_json(path)
                if saved["protocol"] != digest or saved["job"] != job:
                    raise ValueError(f"Incompatible record {path}")
                row = saved["result"]
                for key in ("episode_id", "mode", "sampling_seed"):
                    if row[key] != job[key]:
                        raise ValueError(f"Mismatched {key} in {path}")
            else:
                capture = job["slot"] % 20 == 0 or not any(r["outcome"] == "dead_end" for r in rows)
                row = attempt(browser, actors, job, puzzle, capture)
                write_json(path, dict(protocol=digest, job=job, result=row))
                fresh += 1
                if row["outcome"] not in {"solved", "dead_end"}:
                    print(job["episode_id"], row["outcome"], row["detail"][:100], flush=True)
            rows.append(row)
            if i % 40 == 0:
                print(
                    f"{i}/800 | {sum(r['completed'] for r in rows)} verified | "
                    f"{perf_counter() - matrix:.1f}s",
                    flush=True,
                )
        matrix_seconds = perf_counter() - matrix
        if identities(actors) != design["models"]:
            raise RuntimeError("Actor identity changed during inference")
        if fresh or not (OUT / "benchmark.json").exists():
            write_json(
                OUT / "benchmark.json",
                dict(
                    protocol=digest,
                    episodes=rows,
                    new_attempts=fresh,
                    last_matrix_seconds=matrix_seconds,
                    last_run_seconds=perf_counter() - started,
                    peak_process_mib=peak_mib(),
                    actor_identity_after=identities(actors),
                ),
            )
        print(f"{fresh} new attempts, actor digests unchanged", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with run_lock(OUT):
        main()

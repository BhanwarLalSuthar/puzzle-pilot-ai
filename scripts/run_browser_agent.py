"""Run the local browser agent and its fixed 100-episode benchmark."""

import argparse
import csv
import json
import math
import platform
import statistics
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from playwright.sync_api import Browser, Error  # noqa: E402
from scripts.encode_browser_trace import encode, local_encoder  # noqa: E402
from scripts.smoke_neural_search import peak_mib  # noqa: E402

from puzzle_pilot.automation.browser import (  # noqa: E402
    DEFAULT_URL,
    BrowserOptions,
    browser_error,
    elapsed_ms,
    isolated_page,
    launch,
)
from puzzle_pilot.automation.neural import MODES, Actors, NeuralSolver  # noqa: E402
from puzzle_pilot.automation.result import AgentError, EpisodeResult  # noqa: E402
from puzzle_pilot.automation.runner import run_episode  # noqa: E402
from puzzle_pilot.automation.solver import Solver  # noqa: E402
from puzzle_pilot.evaluation.held_out_run import model_fingerprint  # noqa: E402

OUTPUT = ROOT / "experiments" / "phase8b"
SCHEDULE = tuple((size, seed) for size in range(4, 9) for seed in range(1000, 1020))


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def timing(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def summarize(results: list[EpisodeResult]) -> dict:
    totals = (
        "attempted_clicks",
        "confirmed_placements",
        "invalid_actions",
        "unexpected_removals",
        "state_mismatches",
        "timeouts",
        "recovered_timeouts",
    )
    times = (
        "context_ms",
        "generation_ms",
        "extraction_ms",
        "reconstruction_ms",
        "solving_ms",
        "execution_ms",
        "total_ms",
    )
    completed = [r for r in results if r.completed]
    return {
        "attempted": len(results),
        "completed": len(completed),
        "completion_rate": len(completed) / len(results),
        "unique_canonical_layouts": len({r.fingerprint for r in results if r.fingerprint}),
        "outcomes": {
            name: sum(r.outcome == name for r in results)
            for name in sorted({r.outcome for r in results})
        },
        **{name: sum(getattr(r, name) for r in results) for name in totals},
        "timings_completed_only": {
            **{
                name: timing([getattr(r, name) for r in completed if getattr(r, name) is not None])
                for name in times
            },
            "per_click_verification_ms": timing(
                [value for r in completed for value in r.verification_ms]
            ),
        },
    }


def benchmark(
    browser: Browser, options: BrowserOptions, solver: Solver, output: Path = OUTPUT
) -> list[EpisodeResult]:
    results = []
    for size, seed in SCHEDULE:
        result = EpisodeResult(size, seed)
        label = f"benchmark-{size}x{size}-{seed}"
        screenshots = not any(r.size == size and r.completed for r in results)
        started = perf_counter()
        try:
            with isolated_page(browser, options) as page:
                result.context_ms = elapsed_ms(started)
                run_episode(
                    page,
                    options,
                    solver,
                    result,
                    output,
                    label,
                    screenshots=screenshots,
                    trace=True,
                )
        except Error as exc:
            failure = browser_error(exc)
            result.outcome, result.detail = failure.outcome, str(failure)
        results.append(result)
        if not result.completed:
            print(f"{label} {result.outcome}: {result.detail}", flush=True)
        if seed == 1019:
            group = [r for r in results if r.size == size]
            print(f"{size}x{size}: {sum(r.completed for r in group)}/20 complete", flush=True)
    return results


def save_benchmark(
    results: list[EpisodeResult],
    options: BrowserOptions,
    startup_ms: float,
    browser_version: str | None,
    output: Path = OUTPUT,
) -> None:
    rows = [r.as_dict() for r in results]
    write_json(
        output / "benchmark.json",
        {
            "argv": [sys.executable, *sys.argv],
            "system": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "playwright": version("playwright"),
            "browser": options.channel,
            "browser_version": browser_version,
            "browser_startup_ms": startup_ms,
            "origin": options.url,
            "viewport": [options.width, options.height],
            "headless": True,
            "delay_ms": options.delay_ms,
            "timeout_ms": options.timeout_ms,
            "tracing": True,
            "profile": "configs/search/phase7h2.json",
            "episodes": rows,
        },
    )
    with (output / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = [key for key in rows[0] if key != "observations"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(row[key]) if isinstance(row[key], list) else row[key]
                    for key in fields
                }
            )
    write_json(
        output / "summary.json",
        {
            "browser_startup_ms": startup_ms,
            "overall": summarize(results),
            "per_size": {
                size: summarize([r for r in results if r.size == size]) for size in range(4, 9)
            },
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=range(4, 9), default=6)
    parser.add_argument("--seed", type=int, help="Use the reproducible entry URL")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headed", action="store_true")
    display.add_argument("--headless", action="store_true", help="Default")
    parser.add_argument("--browser", choices=("chrome", "chromium"), default="chrome")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument("--timeout-ms", type=int, default=10_000)
    parser.add_argument("--screenshot", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--keep-open", action="store_true", help="Wait for Enter before closing")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--solver",
        choices=MODES,
        default="classical",
        help=" | ".join(f"{key} = {value}" for key, value in MODES.items()),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--video", action="store_true", help="Record demo with Playwright")
    args = parser.parse_args()
    if args.benchmark and (args.solver != "classical" or args.video):
        parser.error("For the matched six-mode benchmark run scripts/benchmark_browser.py")
    output = ROOT / "experiments/phase8c/demos" / args.solver
    if args.benchmark:
        output = OUTPUT
        if (output / "benchmark.json").exists():
            output = OUTPUT.with_name("phase8b-repeat-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    elif (output / "demo.json").exists():
        output = output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    label = f"demo-{args.size}x{args.size}"
    encoder = local_encoder() if args.video else None
    trace = args.trace or encoder is not None
    if args.benchmark and (args.headed or args.delay_ms or args.keep_open or args.seed is not None):
        parser.error("Benchmark uses a fixed seeded schedule, headless mode and zero delay")
    if args.seed is not None and not 0 <= args.seed < 2**53:
        parser.error("--seed must be a JavaScript-safe nonnegative integer")
    try:
        options = BrowserOptions(
            url=args.url,
            channel=args.browser,
            headed=args.headed,
            width=args.width,
            height=args.height,
            timeout_ms=args.timeout_ms,
            delay_ms=args.delay_ms,
            video_dir=output / "videos" if args.video and not encoder else None,
        )
        solver = Actors(args.device).solver(args.solver, args.sampling_seed, args.temperature)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"{MODES[args.solver]} | {args.device}", flush=True)
    actor = solver.actor if isinstance(solver, NeuralSolver) else None
    before = model_fingerprint(actor.model) if actor else None
    result = EpisodeResult(args.size, args.seed)
    started = perf_counter()
    browser_version = None
    results = []
    try:
        with launch(options) as browser:
            result.startup_ms = elapsed_ms(started)
            browser_version = browser.version
            if args.benchmark:
                results = benchmark(browser, options, solver, output)
            else:
                started_context = perf_counter()
                with isolated_page(browser, options) as page:
                    result.context_ms = elapsed_ms(started_context)
                    run_episode(
                        page,
                        options,
                        solver,
                        result,
                        output,
                        label,
                        verbose=args.verbose,
                        screenshots=args.screenshot,
                        trace=trace,
                        keep_success_trace=trace,
                    )
                    print(
                        f"{result.outcome} | {result.confirmed_placements} placements | "
                        f"{result.total_ms:.1f} ms after context startup",
                        flush=True,
                    )
                    if page.video:
                        result.artifacts.append(str(page.video.path()))
                    if args.keep_open and not page.is_closed():
                        try:
                            input("Press Enter to close the browser. ")
                        except EOFError:
                            pass
    except (AgentError, Error) as exc:
        failure = exc if isinstance(exc, AgentError) else browser_error(exc)
        result.outcome, result.detail = failure.outcome, str(failure)
        print(f"{result.outcome}: {result.detail}", file=sys.stderr)
    if result.startup_ms is None:
        result.startup_ms = elapsed_ms(started)
    if args.benchmark:
        if not results:
            results = [
                EpisodeResult(size, seed, result.outcome, result.detail) for size, seed in SCHEDULE
            ]
        save_benchmark(results, options, result.startup_ms, browser_version, output)
        print(output)
        return int(not all(r.completed for r in results))
    if encoder and (archive := next((p for p in result.artifacts if p.endswith(".zip")), None)):
        video = output / "videos" / f"{label}.webm"
        try:
            encode(Path(archive), video, encoder)
            result.artifacts.append(str(video))
        except (ValueError, OSError, RuntimeError) as exc:
            result.artifact_errors.append(str(exc))
    if args.video and not any(p.endswith(".webm") and Path(p).is_file() for p in result.artifacts):
        result.artifact_errors.append("Video unavailable. Check the local FFmpeg installation.")
    for error in result.artifact_errors:
        print(error, file=sys.stderr)
    after = model_fingerprint(actor.model) if actor else None
    if before != after:
        raise RuntimeError("Model tensors changed during inference")
    metrics = dict(
        device=args.device,
        tensor_sha256=after,
        peak_process_mib=peak_mib(),
        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20
        if actor and args.device == "cuda"
        else None,
        command=[sys.executable, *sys.argv],
        browser_version=browser_version,
    )
    write_json(output / "demo.json", result.as_dict() | metrics)
    print(f"{result.neural_calls} neural calls | {result.inference_ms:.1f} ms ranking | {output}")
    if result.detail:
        print(result.detail, file=sys.stderr)
    return int(not result.completed or bool(result.artifact_errors))


if __name__ == "__main__":
    raise SystemExit(main())

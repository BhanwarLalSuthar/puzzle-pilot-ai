"""Run a bounded local reliability check in installed Chrome."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Barrier
from time import perf_counter

import httpx
from playwright.sync_api import Page, Route, expect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puzzle_pilot.automation.browser import (  # noqa: E402
    DEFAULT_URL,
    BrowserOptions,
    isolated_page,
    launch,
    local_origin,
)
from puzzle_pilot.automation.result import EpisodeResult, Outcome  # noqa: E402
from puzzle_pilot.automation.runner import run_episode  # noqa: E402
from puzzle_pilot.environment import PuzzleBoard  # noqa: E402
from puzzle_pilot.search.actors import MODES, Actors  # noqa: E402

RECORDING = "**/api/puzzles/*/lab"


def watch(page: Page, results: dict) -> None:
    def response(reply):
        if "/api/" in reply.url:
            label = "injected_http" if "x-phase8e-fixture" in reply.headers else "http"
            results[label][reply.status] += 1

    page.on("response", response)
    page.on("pageerror", lambda error: results["unhandled"].append(str(error)))
    page.on(
        "console",
        lambda message: (
            results["console_errors"].append(message.text) if message.type == "error" else None
        ),
    )
    page.on(
        "requestfailed",
        lambda request: (
            results["failed_requests"].append(request.failure) if "/api/" in request.url else None
        ),
    )


def verify_recording(trace: dict, game: dict) -> None:
    board = PuzzleBoard(game["regions"])
    for i, (frame, action) in enumerate(zip(trace["frames"], trace["actions"], strict=True)):
        assert frame["path"] == trace["actions"][:i] and frame["action"] == action
        if frame["ranking"]:
            assert sorted(c["action"] for c in frame["ranking"]) == [
                i for i, legal in enumerate(board.get_action_mask()) if legal
            ]
        board.place_queen(*divmod(action, game["size"]))
    if trace["status"] in {"SOLVED", "DEAD_END"}:
        assert board.status.value == trace["status"]
    else:
        assert trace["status"] == "BUDGET_EXHAUSTED" and not trace["actions"]
        assert trace["search"]["budget"]


def finish(page: Page, results: dict, *, animate: bool = False) -> None:
    slider = page.get_by_role("slider")
    if slider.is_enabled():
        if animate:
            page.get_by_label("Playback speed").select_option("4")
            page.get_by_role("button", name="Run", exact=True).click()
            expect(slider).to_have_value(slider.get_attribute("max"))
        else:
            slider.press("End")
    traces = results["current"]
    if len(traces) == 2:
        counts = page.locator(".lane").evaluate_all(
            "lanes => lanes.map(lane => lane.querySelectorAll('.position .queen').length)"
        )
    else:
        counts = [page.locator(".position .queen").count()]
    expected = [len(trace["actions"]) for trace in traces]
    if counts != expected:
        results["state_mismatches"].append({"actual": counts, "expected": expected})
    assert counts == expected
    results["completed"].extend({k: t[k] for k in ("mode", "status")} for t in traces)


def lab_matrix(page: Page, results: dict, origin: str) -> None:
    games = {}

    def watch_game(reply):
        if reply.url == origin + "/api/puzzles" and reply.status == 201:
            game = reply.json()
            games[game["id"]] = game

    def load(action):
        with page.expect_response(lambda r: r.url.endswith("/lab") and r.status == 200) as reply:
            action()
        recording = reply.value.json()
        page.get_by_role("slider").wait_for()
        game = games[recording["id"]]
        assert game["revision"] == recording["revision"]
        for trace in recording["traces"]:
            verify_recording(trace, game)
        results["current"] = recording["traces"]
        return game

    page.on("response", watch_game)
    page.goto(origin + "/#play")
    play = page.get_by_test_id("puzzle-board")
    human_id = play.get_attribute("data-puzzle-id")
    game = load(lambda: page.get_by_role("link", name="AI Lab").click())
    current = "supervised-greedy"
    picker = page.get_by_label("Select puzzle")
    mode = page.get_by_label("Solver", exact=True)
    slider = page.get_by_role("slider")
    results["matrix"] = []
    for size in range(4, 9):
        game = load(partial(picker.select_option, str(-size)))
        assert game["size"] == size
        for choice in (current, *(m for m in MODES if m != current)):
            if current != choice:
                load(partial(mode.select_option, choice))
                results["model_switches"] += 1
            current = choice
            assert [t["mode"] for t in results["current"]] == [choice]
            finish(page, results, animate=size == 4)
            results["matrix"].append(
                {"size": size, "mode": choice, "status": results["current"][0]["status"]}
            )
    # Exercise normal replacement, the unchanged human session, and both comparison lanes.
    for i in range(20):
        previous = game["id"]
        game = load(lambda: page.get_by_role("button", name="New puzzle").click())
        assert game["id"] != previous and game["size"] == 8
        results["replacements"] += 1
        if i < 10:
            compare = page.get_by_role("button", name="Compare")
            load(compare.click)
            finish(page, results)
            assert len(results["current"]) == 2
            results["comparisons"] += 1
            load(compare.click)
        if i % 4 == 0:
            page.get_by_role("link", name="Play").click()
            expect(play).to_have_attribute("data-puzzle-id", human_id)
            expect(play).to_have_attribute("data-revision", "0")
            game = load(lambda: page.get_by_role("link", name="AI Lab").click())
            results["navigation_round_trips"] += 1
            game = load(lambda: picker.select_option("-8"))
            current = "supervised-greedy"

    game = load(lambda: picker.select_option("2"))
    load(lambda: mode.select_option("rl-sampled"))
    selection = page.locator(".position [data-selected=true]")
    sampled = selection.get_attribute("aria-label")
    run = page.get_by_role("button", name="Run", exact=True)
    run.click()
    page.get_by_role("button", name="Pause").click()
    run.click()
    page.get_by_role("button", name="Restart").click()
    expect(slider).to_have_value("0")
    page.get_by_role("button", name="Next step").click()
    page.get_by_role("button", name="Previous step").click()
    expect(selection).to_have_attribute("aria-label", sampled)
    run.click()
    page.get_by_role("button", name="Switch to dark theme").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.get_by_role("button", name="Pause").click()
    page.emulate_media(reduced_motion="reduce")
    skip = page.get_by_role("button", name="Skip to playback")
    page.get_by_role("button", name="Apply", exact=True).focus()
    page.keyboard.press("Tab")
    expect(skip).to_be_focused()
    assert skip.evaluate("(el) => getComputedStyle(el).outlineStyle") == "solid"
    skip.press("Enter")
    expect(slider).to_be_focused()
    assert selection.evaluate("(el) => getComputedStyle(el).transitionDuration") == "0s"
    before_refresh = game["id"]
    game = load(page.reload)
    assert game["id"] != before_refresh
    expect(mode).to_have_value("supervised-greedy")
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.remove_listener("response", watch_game)


def faults(page: Page, results: dict) -> None:
    def reply(route: Route, status: int, body: str) -> None:
        route.fulfill(status=status, body=body, headers={"x-phase8e-fixture": "1"})

    mode = page.get_by_label("Solver", exact=True)
    slider = page.get_by_role("slider")
    retry = page.get_by_role("button", name="Retry")
    alert = page.get_by_role("alert")
    for status, body in [(200, ""), (200, '{"traces":[{}]}'), (502, "Backend unavailable")]:
        page.route(RECORDING, partial(reply, status=status, body=body), times=1)
        mode.select_option(
            "rl-greedy" if mode.input_value() == "supervised-greedy" else "supervised-greedy"
        )
        expect(alert).to_be_visible()
        expect(slider).to_have_count(0)
        retry.click()
        expect(slider).to_be_visible()
        results["fault_recoveries"] += 1

    # Hold an actual recording response at the browser boundary during solver replacement.
    held = []
    page.route(RECORDING, lambda route: held.append(route), times=1)
    with page.expect_request(lambda request: request.url.endswith("/lab")):
        mode.select_option("rl-sampled")
    expect(page.get_by_text("Loading recording…")).to_be_visible()
    mode.select_option("classical")
    expect(page.get_by_text("Available columns", exact=False)).to_be_visible()
    assert len(held) == 1
    late = held.pop()
    late.fulfill(response=late.fetch(), headers={"x-phase8e-fixture": "1"})
    expect(mode).to_have_value("classical")
    expect(page.get_by_text("Available columns", exact=False)).to_be_visible()
    results["stale_checks"] += 1

    held = []
    picker = page.get_by_label("Select puzzle")
    page.route("**/api/puzzles", lambda route: held.append(route), times=1)
    with page.expect_request(lambda request: request.url.endswith("/api/puzzles")):
        picker.select_option("-4")
    expect(page.get_by_text("Loading puzzle…")).to_be_visible()
    picker.select_option("-8")
    expect(page.locator(".position .cell")).to_have_count(64)
    assert len(held) == 1
    late = held.pop()
    late.fulfill(response=late.fetch(), headers={"x-phase8e-fixture": "1"})
    expect(page.locator(".position .cell")).to_have_count(64)
    results["stale_checks"] += 1

    def limit(route: Route) -> None:
        body = route.request.post_data_json | {"nodes": 1}
        route.fulfill(response=route.fetch(post_data=body))

    page.route(RECORDING, limit, times=1)
    mode.select_option("rl-hybrid")
    expect(page.get_by_text("before verifying a solution", exact=False)).to_be_visible()
    expect(slider).to_be_disabled()
    page.get_by_role("button", name="Search exploration").click()
    slider.press("End")
    expect(page.locator(".position .queen")).to_have_count(1)
    expect(page.locator(".outcome h2")).to_have_text("Budget exhausted")
    results["budget_checks"] += 1


def concurrent(api: str) -> list[dict]:
    barrier = Barrier(6)
    with httpx.Client(base_url=api, timeout=15) as client:
        game = client.post("/api/puzzles", json={"size": 8, "seed": 83000}).json()

        def hit(i: int) -> dict:
            barrier.wait(10)
            start = perf_counter()
            if i == 5:
                response = client.get("/api/health")
            else:
                body = {"revision": 0, "size": 8, "solvers": ["supervised-hybrid", "rl-hybrid"]}
                response = client.post(f"/api/puzzles/{game['id']}/lab", json=body)
                if response.is_success:
                    assert response.json()["id"] == game["id"]
                    for trace in response.json()["traces"]:
                        verify_recording(trace, game)
            return {
                "request": i,
                "status": response.status_code,
                "ms": (perf_counter() - start) * 1000,
            }

        with ThreadPoolExecutor(max_workers=6) as pool:
            findings = list(pool.map(hit, range(6)))
        assert findings[-1]["status"] == 200
        assert set(r["status"] for r in findings) <= {200, 503}
        assert client.get(f"/api/puzzles/{game['id']}").json() == game
    return findings


def working_set(pid: int) -> float:
    counters = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).WorkingSet64"],
        text=True,
    )
    return int(counters.strip()) / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--api-pid", required=True, type=int)
    parser.add_argument("--api-log", required=True, type=Path)
    args = parser.parse_args()
    origin, api = local_origin(args.url), local_origin(args.api)
    options = BrowserOptions(url=origin)
    output = ROOT / "experiments/phase8e" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(output, flush=True)
    results = {
        "http": Counter(),
        "injected_http": Counter(),
        "console_errors": [],
        "unhandled": [],
        "failed_requests": [],
        "state_mismatches": [],
        "completed": [],
        "replacements": 0,
        "model_switches": 0,
        "comparisons": 0,
        "navigation_round_trips": 0,
        "stale_checks": 0,
        "fault_recoveries": 0,
        "budget_checks": 0,
        "episodes": [],
        "api_working_set_mib": [working_set(args.api_pid)],
    }
    try:
        with launch(options) as browser:
            results["chrome"] = browser.version
            with isolated_page(browser, options) as page:
                watch(page, results)
                cdp = page.context.new_cdp_session(page)

                def heap():
                    cdp.send("HeapProfiler.collectGarbage")
                    return cdp.send("Runtime.getHeapUsage")["usedSize"] / 2**20

                results["browser_js_heap_mib"] = [heap()]
                lab_matrix(page, results, origin)
                faults(page, results)
                results["browser_js_heap_mib"].append(heap())
            print("Finished the Lab matrix and recovery checks.", flush=True)
            actors = Actors()
            for i in range(10):
                mode = list(MODES)[i % len(MODES)]
                with isolated_page(browser, options) as page:
                    watch(page, results)
                    result = run_episode(
                        page,
                        options,
                        actors.solver(mode),
                        EpisodeResult(size=4 + i % 5, seed=83000),
                        output,
                        f"{i}-{mode}",
                    )
                    results["episodes"].append(result.as_dict())
                    assert result.outcome in (Outcome.SOLVED, Outcome.DEAD_END), result.detail
                    assert result.state_mismatches == result.invalid_actions == 0
        results["concurrent"] = concurrent(api)
        assert not (results["unhandled"] or results["state_mismatches"])
        assert all(status < 400 for status in results["http"])
        print("Finished 10 browser-agent episodes and the concurrent request check.", flush=True)
    finally:
        results["api_working_set_mib"].append(working_set(args.api_pid))
        results["api_model_loads"] = Counter(
            line.split()[-1]
            for line in args.api_log.read_text(encoding="utf-8").splitlines()
            if "Loaded verified Lab actor " in line
        )
        results.pop("current", None)
        (output / "reliability.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    assert results["api_model_loads"] == {"V2-D": 1, "RL-P2": 1}


if __name__ == "__main__":
    main()

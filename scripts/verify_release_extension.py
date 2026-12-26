"""Run the extracted release in Windows Chrome for Testing with a fresh profile."""

import argparse
import ctypes
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from contextlib import contextmanager
from copy import copy
from itertools import product
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

import verify_extension as chrome
from package_extension import EVIDENCE, RELEASE, ROOT, digest, inventory, require, write
from verify_browser_models import ORIGIN, PROBE

sys.path.insert(0, str(ROOT / "src"))
from puzzle_pilot.environment import PuzzleBoard  # noqa: E402
from puzzle_pilot.generation.canonical import puzzle_fingerprint  # noqa: E402
from puzzle_pilot.solvers import BacktrackingSolver  # noqa: E402

MODES = (
    "classical",
    "supervised-greedy",
    "rl-greedy",
    "rl-sampled",
    "supervised-hybrid",
    "rl-hybrid",
)
TERMINAL = ("COMPLETED", "DEAD_END", "PAUSED", "REJECTED", "ERROR", "STOPPED", "USER_CONTROL")
DEMO = ORIGIN + "demo.html"


def extract(archive, path):
    with ZipFile(archive) as zipped:
        require(zipped.testzip() is None, "Invalid ZIP CRC")
        names = [PurePosixPath(member) for member in zipped.namelist()]
        require(
            len(set(names)) == len(names)
            and all(
                len(name.parts) > 1
                and name.parts[0] == archive.stem
                and ".." not in name.parts
                and ":" not in str(name)
                and "\\" not in str(name)
                for name in names
            ),
            "Unexpected ZIP paths",
        )
        zipped.extractall(path)
    folder = path / archive.stem
    files = {row["path"]: row["sha256"] for row in inventory(folder)}
    expected = dict(
        (file, sha)
        for sha, file in (
            line.split("  ", 1)
            for line in (folder / "SHA256SUMS.txt").read_text("utf8").splitlines()
        )
    )
    files.pop("SHA256SUMS.txt")
    require(files == expected, "Extracted file inventory or checksums differ")
    return folder / "extension", len(files)


def until(panel, code, seconds=12):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if panel.js(code):
            return
        panel.page.wait_for_timeout(80)
    raise TimeoutError(panel.report())


def active(panel):
    return panel.js(
        "(async()=>{const [tab]=await chrome.tabs.query({active:true,currentWindow:true});"
        "return tab?.url===chrome.runtime.getURL('demo.html') && "
        "(await chrome.windows.get(tab.windowId)).focused && !document.hidden})()"
    )


def foreground_matches(panel):
    pid = next(
        p["id"]
        for p in panel.browser.send("SystemInfo.getProcessInfo")["processInfo"]
        if p["type"] == "browser"
    )
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    foreground = ctypes.c_ulong()
    hwnd = user32.GetForegroundWindow()
    if hwnd:
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(foreground))
    return foreground.value == pid


class Network:
    def __init__(self):
        self.requests = []
        self.unexpected = []
        self.targets = {}

    def route(self, route):
        self.unexpected.append(["route", urlsplit(route.request.url).scheme])
        route.abort()

    def see(self, target, url):
        if url.startswith(ORIGIN):
            self.requests.append([target, url.removeprefix(ORIGIN)])
        elif urlsplit(url).scheme in ("http", "https", "ws", "wss"):
            self.unexpected.append([target, urlsplit(url).scheme])

    def receive(self, message):
        if message["sessionId"] not in self.targets:
            return
        event = json.loads(message["message"])
        if event.get("method") == "Network.requestWillBeSent":
            self.see(self.targets[message["sessionId"]], event["params"]["request"]["url"])

    def attach(self, panel):
        panel.call(
            "Target.setAutoAttach", autoAttach=True, waitForDebuggerOnStart=False, flatten=False
        )
        worker_target = next(
            row
            for row in panel.browser.send("Target.getTargets")["targetInfos"]
            if row["type"] == "worker" and row["url"].startswith(ORIGIN)
        )
        worker = copy(panel)
        worker.session = panel.browser.send(
            "Target.attachToTarget",
            {
                "targetId": worker_target["targetId"],
            },
        )["sessionId"]
        worker.replies = {}
        panel.browser.on("Target.receivedMessageFromTarget", worker.receive)
        panel.browser.on("Target.receivedMessageFromTarget", self.receive)
        self.targets.update({panel.session: "panel", worker.session: "inference_worker"})
        for target in (panel, worker):
            target.call("Network.enable")
            target.call(
                "Network.setBlockedURLs", urls=["http://*", "https://*", "ws://*", "wss://*"]
            )
        worker.js("(" + PROBE + ")()")
        return worker


@contextmanager
def clean_chrome(pw, extension, network):
    exe = next(
        (Path(os.environ["LOCALAPPDATA"]) / "ms-playwright").glob(
            "chromium-*/chrome-win64/chrome.exe"
        )
    )
    with tempfile.TemporaryDirectory(
        prefix="puzzlepilot-chrome-", ignore_cleanup_errors=True
    ) as profile:
        default = Path(profile) / "Default"
        default.mkdir()
        write(default / "Preferences", {"extensions": {"pinned_extensions": [chrome.ID]}})
        context = pw.chromium.launch_persistent_context(
            profile,
            executable_path=exe,
            headless=False,
            no_viewport=True,
            args=[
                f"--load-extension={extension}",
                f"--disable-extensions-except={extension}",
                "--window-size=1480,970",
                "--force-renderer-accessibility",
                "--disable-background-networking",
                "--no-first-run",
                "--disable-sync",
            ],
        )
        try:
            context.route("http://**/*", network.route)
            context.route("https://**/*", network.route)
            context.on("request", lambda request: network.see("context", request.url))
            yield context
        finally:
            context.close()


def open_demo(context, screenshot=None):
    page = context.pages[0]
    if screenshot:
        page.goto("chrome://extensions/")
        page.locator("extensions-item").filter(has_text="PuzzlePilot").wait_for(timeout=8000)
        page.screenshot(path=screenshot)
    page.goto(DEMO)
    page.get_by_test_id("puzzle-board").wait_for()
    page.wait_for_timeout(750)
    panel = chrome.Panel(context, page)
    until(
        panel,
        "document.body.innerText.includes('Offline demo') && "
        "!!document.querySelector('.primary:enabled')",
    )
    require(active(panel), "Chrome did not focus the active demo tab and panel")
    return panel


def snapshot(page):
    return page.get_by_test_id("puzzle-board").evaluate(
        """board => ({
          id: board.dataset.puzzleId, revision: +board.dataset.revision,
          regions: [...board.children].map(c => +c.dataset.region),
          queens: [...board.children].flatMap((c,i) => c.dataset.queen === 'true' ? [i] : []),
          status: document.querySelector('[data-testid="board-status"]').dataset.status,
        })"""
    )


def region_matrix(flat, size):
    return [flat[i : i + size] for i in range(0, size * size, size)]


def freeze_layouts(panel):
    frozen = {}
    seen = set()
    for size in range(4, 9):
        panel.page.get_by_label("Board size").select_option(str(size))
        first = snapshot(panel.page)
        for _ in range(3):
            current = snapshot(panel.page)
            rows = region_matrix(current["regions"], size)
            identity = puzzle_fingerprint(rows)
            require(
                identity not in seen and not current["queens"], "Duplicate or prefilled demo puzzle"
            )
            require(
                BacktrackingSolver().count_solutions(PuzzleBoard(rows)) == 1,
                "Demo puzzle is not unique",
            )
            seen.add(identity)
            if current["regions"] == first["regions"]:
                frozen[size] = dict(fingerprint=identity, regions=rows)
            panel.page.get_by_role("button", name="New puzzle").click()
        require(snapshot(panel.page)["regions"] == first["regions"], "Demo did not cycle")
    return frozen


def one_episode(panel, size, mode, layout, network):
    page = panel.page
    if panel.report()["state"] == "PAUSED":
        panel.click("Stop")
    page.get_by_label("Board size").select_option(str(size))
    page.get_by_role("button", name="Reset", exact=True).click()
    initial = snapshot(page)
    require(
        region_matrix(initial["regions"], size) == layout["regions"], "Wrong frozen demo puzzle"
    )
    page.get_by_test_id("puzzle-board").evaluate(
        """board => {
          window.audit = [];
          new MutationObserver(() => audit.push([...board.children].flatMap((c,i) =>
            c.dataset.queen === 'true' ? [i] : [])))
            .observe(board, {attributes:true, attributeFilter:['data-revision']});
        }"""
    )
    panel.select(mode)
    focus_before, os_before = active(panel), foreground_matches(panel)
    if not focus_before:
        return dict(size=size, mode=mode, outcome="focus_interruption", started=False)
    before_network = len(network.unexpected)
    panel.click("Start Agent")
    report = panel.wait(*TERMINAL, seconds=50)
    final = snapshot(page)
    metrics = report["metrics"]
    actions = metrics["actions"]
    audit = page.evaluate("audit")
    replay = PuzzleBoard(layout["regions"])
    legal = True
    for action in actions:
        row, col = divmod(action, size)
        if not replay.can_place(row, col):
            legal = False
            break
        replay.place_queen(row, col)
    agrees = (
        legal
        and final["id"] == initial["id"]
        and final["regions"] == initial["regions"]
        and final["revision"] == metrics["verified"] == len(actions)
        and final["queens"] == sorted(actions)
        and audit == [sorted(actions[: i + 1]) for i in range(len(actions))]
        and replay.status.value == final["status"]
    )
    if agrees and report["state"] == "COMPLETED" and final["status"] == "SOLVED":
        outcome = "verified_completion"
    elif (
        agrees
        and report["state"] == "DEAD_END"
        and final["status"] == "DEAD_END"
        and mode in MODES[1:4]
    ):
        outcome = "genuine_model_dead_end"
    elif not agrees:
        outcome = "automation_defect"
    elif report.get("recognitionRejected"):
        outcome = "recognition_rejection"
    elif report.get("failure") in ("MODEL", "WORKER", "BUDGET_EXHAUSTED"):
        outcome = "runtime_failure"
    elif report["state"] == "PAUSED" and any(
        word in report["message"].lower()
        for word in ("focus", "window changed", "tab changed", "interaction detected")
    ):
        outcome = "focus_interruption"
    else:
        outcome = "automation_defect"
    return dict(
        size=size,
        mode=mode,
        fingerprint=layout["fingerprint"],
        outcome=outcome,
        started=True,
        report=report,
        observed_queens=audit,
        replay_agrees=agrees,
        final_status=final["status"],
        window_focus_start=focus_before,
        window_focus_end=active(panel),
        windows_foreground_start=os_before,
        windows_foreground_end=foreground_matches(panel),
        unexpected_requests=len(network.unexpected) - before_network,
    )


def manual_controls(panel, checks, evidence):
    p = panel
    page = p.page
    if p.report()["state"] == "PAUSED":
        p.click("Stop")
    page.get_by_label("Board size").select_option("4")
    page.get_by_role("button", name="Reset", exact=True).click()
    cell = page.get_by_test_id("cell-0-0")
    cell.click()
    require(snapshot(page)["queens"] == [0], "Manual placement did not register")
    cell.click()
    require(snapshot(page)["queens"] == [], "Manual removal did not register")
    page.get_by_role("button", name="Reset", exact=True).click()
    p.select("classical")
    p.click("Slow")
    p.click("Start Agent")
    p.wait("EXECUTING")
    p.shot("autonomous-solving")
    p.click("Pause")
    p.wait("PAUSED")
    paused = snapshot(page)["revision"]
    page.wait_for_timeout(1700)
    require(snapshot(page)["revision"] == paused, "Unexpected placement while paused")
    p.click("Fast")
    p.click("Resume")
    p.wait("COMPLETED")
    p.shot("completed-panel")
    page.screenshot(path=evidence / "screenshots/completed-puzzle.png")
    checks["pause_resume"] = dict(paused_revision=paused, final_revision=snapshot(page)["revision"])
    for button, state in (("Stop", "STOPPED"), ("Take Over", "USER_CONTROL")):
        page.get_by_role("button", name="Reset", exact=True).click()
        p.click("Slow")
        p.click("Start Agent")
        p.wait("EXECUTING")
        p.click(button)
        p.wait(state)
        page.wait_for_timeout(1600)
        require(snapshot(page)["revision"] == 0, f"Unexpected placement after {button}")
        checks[button] = state
    cell.click()
    require(snapshot(page)["queens"] == [0], "Manual takeover failed")
    checks["manual_placement_and_removal"] = True
    page.get_by_role("button", name="Reset", exact=True).click()
    p.click("Start Agent")
    p.wait("EXECUTING")
    p.call("ServiceWorker.enable")
    p.call("ServiceWorker.stopAllWorkers")
    result = p.wait("PAUSED")
    require(
        "worker" in result["message"] and snapshot(page)["revision"] == 0,
        "Worker restart guard failed",
    )
    p.click("Fast")
    p.click("Resume")
    p.wait("COMPLETED")
    checks["service_worker_restart"] = dict(interruption=result["message"], resumed="COMPLETED")


def missing_resource(pw, extension, resource, network):
    with tempfile.TemporaryDirectory(prefix="PuzzlePilot-missing-") as temporary:
        missing = Path(temporary) / "extension"
        shutil.copytree(extension, missing)
        (missing / resource).unlink()
        with clean_chrome(pw, missing, network) as context:
            panel = open_demo(context)
            panel.select("supervised-greedy")
            panel.click("Start Agent")
            result = panel.wait("PAUSED")
            require(
                result.get("failure") == "MODEL" and snapshot(panel.page)["revision"] == 0,
                f"Missing {resource.name} allowed a placement or reported the wrong failure",
            )
            shot = "missing-wasm-error" if resource.suffix == ".wasm" else "missing-model-error"
            panel.shot(shot)
            panel.select("classical")
            panel.click("Fast")
            panel.click("Resume")
            panel.wait("COMPLETED")
            return dict(message=result["message"], classical="COMPLETED")


def run(archive, evidence):
    chrome.OUT = evidence
    require(not (evidence / "smoke_results.json").exists(), "Use a fresh evidence directory")
    (evidence / "screenshots").mkdir(exist_ok=True, parents=True)
    extracted = Path(tempfile.mkdtemp(prefix="PuzzlePilot-release-"))
    extension, verified_files = extract(archive, extracted)
    installation = dict(
        archive_sha256=digest(archive),
        extension=str(extension),
        checksum_files=verified_files,
        fresh_profile=True,
        development_build=False,
        install_method="Chrome --load-extension",
        screenshots="screenshots/",
        checks={},
    )
    write(evidence / "installation_verification.json", installation)
    checks = installation["checks"]
    listening = []
    for port in (5173, 5174, 5175, 8000, 8001, 8002):
        with socket.socket() as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                listening.append(port)
    require(not listening, f"Stop any local test backends before offline verification: {listening}")
    network = Network()
    with sync_playwright() as pw:
        with clean_chrome(pw, extension, network) as context:
            panel = open_demo(context, evidence / "screenshots/installed-extension.png")
            installation["browser"] = context.browser.version
            checks.update(manifest=True, toolbar=True, side_panel=True, vision_ready=True)
            panel.shot("runtime-ready")
            panel.page.screenshot(path=evidence / "screenshots/demo-puzzle.png")
            checks["chrome_scripting_probe"] = panel.js(
                "(async()=>{const [tab]=await chrome.tabs.query({active:true,currentWindow:true});"
                "try {await chrome.scripting.executeScript({target:{tabId:tab.id},func:()=>true});"
                "return 'Chrome permitted injection';} catch(e){return String(e)}})()"
            )
            write(evidence / "installation_verification.json", installation)
            worker = network.attach(panel)
            layouts = freeze_layouts(panel)
            panel.click("Fast")
            episodes = []
            smoke = dict(
                layouts=layouts, episodes=episodes, all_demo_layouts_unique=15, target_episodes=30
            )
            for size, mode in product(layouts, MODES):
                episode = one_episode(panel, size, mode, layouts[size], network)
                episodes.append(episode)
                write(evidence / "smoke_results.json", smoke)
                print(
                    f"{len(episodes)}/30  {size}x{size}  {mode}  {episode['outcome']}", flush=True
                )
            assets = worker.js("({requests:assetRequests, wasm_instantiations:instantiations})")
            offline = dict(
                monitored_requests=network.requests,
                unexpected_requests=network.unexpected,
                local_ports_listening=listening,
                worker_assets=assets,
                browser=context.browser.version,
                capture_confirmed=panel.js(
                    "document.querySelector('main').dataset.capture==='verified'"
                ),
                network_scope="Context, panel and dedicated worker with HTTP(S) blocked",
            )
            write(evidence / "offline_verification.json", offline)
            manual_controls(panel, checks, evidence)
            write(evidence / "installation_verification.json", installation)
        (wasm,) = extension.glob("assets/*.wasm")
        checks["missing_model_separate_copy"] = missing_resource(
            pw, extension, Path("models/V2-D.onnx"), network
        )
        checks["missing_wasm_separate_copy"] = missing_resource(
            pw, extension, wasm.relative_to(extension), network
        )
    write(evidence / "installation_verification.json", installation)
    write(evidence / "offline_verification.json", offline)
    require(
        all(
            any(url.endswith(name) for url in assets["requests"])
            for name in ("V2-D.onnx", "RL-P2.onnx", ".wasm")
        )
        and assets["wasm_instantiations"]
        and offline["capture_confirmed"]
        and not network.unexpected,
        "Offline asset, capture or network verification failed",
    )
    print(f"Independently extracted and installed {extension}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", nargs="?", type=Path, default=RELEASE / "PuzzlePilot-v1.0.0-rc.1.zip"
    )
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    run(args.archive.resolve(), args.evidence.resolve())

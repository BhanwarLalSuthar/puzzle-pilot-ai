"""Exercise the production toolbar and side panel with an isolated Chrome profile."""

import json
import re
import socket
import sys
from copy import copy
from urllib.parse import urlsplit

import verify_extension as chrome
from check_extension_recovery import build, start
from verify_browser_models import ORIGIN, PROBE
from verify_extension_focus import Trace, foreground

OUT = chrome.ROOT / "experiments/phase10f"
MODES = [
    "classical",
    "supervised-greedy",
    "rl-greedy",
    "rl-sampled",
    "supervised-hybrid",
    "rl-hybrid",
]
chrome.OUT = OUT
chrome.URL = "http://127.0.0.1:5174/"


def save(name, data):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def fixture():
    source = (chrome.ROOT / "web/src/Board.tsx").read_text("utf8")
    svg = source[source.index("<svg") : source.index("</svg>") + 6].replace("className", "class")
    css = (chrome.ROOT / "web/src/style.css").read_text("utf8")
    return (
        (chrome.ROOT / "scripts/native_fixture.html")
        .read_text("utf8")
        .replace("/* PLAY_CSS */", css)
        .replace("<!-- PLAY_QUEEN -->", svg)
    )


def attach(panel, kind):
    target = next(
        t
        for t in panel.browser.send("Target.getTargets")["targetInfos"]
        if t["type"] == kind and t["url"].startswith(ORIGIN)
    )
    session = copy(panel)
    session.session = panel.browser.send("Target.attachToTarget", {"targetId": target["targetId"]})[
        "sessionId"
    ]
    session.replies = {}
    panel.browser.on("Target.receivedMessageFromTarget", session.receive)
    return session


class Monitor:
    def __init__(self, offline):
        self.offline = offline
        self.game = []
        self.extension = []
        self.unexpected = []
        self.html = fixture() if offline else None

    def prepare(self, context, page):
        def route(r):
            req = r.request
            path = urlsplit(req.url).path
            if not req.url.startswith(chrome.URL) or (
                path.startswith("/api/")
                and any(x in path for x in ("vision", "lab", "predict", "inference"))
            ):
                self.unexpected.append(path)
                r.abort()
                return
            self.game.append(
                [req.method, re.sub(r"^/api/puzzles/[^/]+", "/api/puzzles/{id}", path)]
            )
            if self.offline:
                if path != "/":
                    self.unexpected.append(path)
                    r.abort()
                else:
                    r.fulfill(content_type="text/html; charset=utf-8", body=self.html)
            else:
                r.continue_()

        context.route("http://**/*", route)
        context.route("https://**/*", route)

    def watch(self, panel):
        from check_extension_recovery import until

        until(panel, "document.querySelector('main')?.dataset.vision==='available'", 20)
        panel.call(
            "Target.setAutoAttach", autoAttach=True, waitForDebuggerOnStart=False, flatten=False
        )
        worker = attach(panel, "worker")
        sessions = {panel.session: "panel", worker.session: "worker"}

        def event(msg):
            source = sessions.get(msg["sessionId"])
            if not source:
                return
            data = json.loads(msg["message"])
            if data.get("method") == "Network.requestWillBeSent":
                url = data["params"]["request"]["url"]
                if url.startswith("data:"):
                    return
                self.extension.append([source, urlsplit(url).path])
                if not url.startswith(ORIGIN):
                    self.unexpected.append(urlsplit(url).path)

        panel.browser.on("Target.receivedMessageFromTarget", event)
        for session in (worker, panel):
            session.call("Network.enable")
            session.call("Network.setBlockedURLs", urls=["http://*", "https://*"])
        from profile_native_vision import PROBE as bitmaps

        worker.js("(" + PROBE + ")();(" + bitmaps + ")()")
        self.worker = worker

    def snapshot(self):
        return dict(
            game=self.game,
            extension=self.extension,
            unexpected=self.unexpected,
            worker=self.worker.js(
                "({assetRequests,instantiations,opened,closed,bytes:self.linear?.buffer.byteLength})"
            ),
        )


class PilotTrace(Trace):
    def before_attempt(self, attempt, size, mode):
        if sys.argv[1] == "benchmark":
            super().before_attempt(attempt, size, mode)
        else:
            # Integration also runs on shared desktops. Preserve both signals and
            # never count a Chrome-only observation as OS foreground verification.
            from check_extension_recovery import until

            until(
                self.panel,
                f"""(async()=>{{
              const [t]=await chrome.tabs.query({{active:true,windowId:{self.window}}})
              return !document.hidden && t?.id==={self.tab} &&
                (await chrome.windows.get({self.window})).focused
            }})()""",
                35,
            )
            self.flush_panel()
            self.mark("attempt_start", attempt=attempt, size=size, mode=mode, desktop=foreground())

    def require_foreground(self):
        for attempt in range(5):
            try:
                return super().require_foreground()
            except AssertionError:
                if attempt == 4:
                    raise
                print("Waiting for the disposable Play window in the foreground", flush=True)


def check_offline(panel, network):
    network.watch(panel)
    with PilotTrace(panel, OUT / "offline_focus.jsonl") as trace:
        trace.browser_events()
        panel.shot("initial")
        panel.click("Fast")
        reports = []
        for mode in MODES:
            if reports:
                chrome.load(panel.page, 4, 1)
            trace.mark("offline_start", mode=mode)
            panel.select(mode)
            start(panel)
            r = panel.wait("STOPPED", "COMPLETED", "PAUSED", "ERROR", "REJECTED", "DEAD_END")
            print(mode, r["state"], r["message"], flush=True)
            reports.append(r)
            trace.flush_panel()
            save(
                "offline_verification.json",
                dict(build=build(), reports=reports, network=network.snapshot()),
            )
            assert r["state"] in ("COMPLETED", "DEAD_END"), r
            assert r["metrics"]["verified"] == int(
                panel.page.locator("#grid").get_attribute("data-revision")
            )
            if mode == "classical":
                assert not network.snapshot()["worker"]["assetRequests"]
        assert not network.unexpected


def main():
    global OUT
    action = sys.argv[1]
    OUT.mkdir(exist_ok=True, parents=True)
    if action == "benchmark":
        # Keep the stricter owner-run evidence separate from shared-desktop checks.
        source = OUT / "excluded.json"
        OUT = chrome.OUT = OUT / "owner"
        OUT.mkdir(exist_ok=True)
        save("excluded.json", json.loads(source.read_text()))
    if action == "inventory":
        from benchmark_extension import inventory

        seen = inventory()
        for name in (
            "phase10c/fixtures",
            "phase10d/manifest",
            "phase10e/manifest",
            "phase10a/benchmark",
        ):
            seen.update(
                re.findall("[0-9a-f]{64}", (OUT.parent / (name + ".json")).read_text("utf8"))
            )
        save("excluded.json", sorted(seen))
        return
    if action not in ("offline", "benchmark", "integration"):
        raise ValueError(action)
    offline = action == "offline"
    if offline:
        for port in (8000, 8001, 8002):
            with socket.socket() as s:
                s.settimeout(0.25)
                assert s.connect_ex(("127.0.0.1", port)) != 0
    network = Monitor(offline)
    chrome.run(
        lambda panel: (check_offline if offline else benchmark)(panel, network),
        prepare=network.prepare,
    )


def benchmark(panel, network):
    network.watch(panel)
    with PilotTrace(panel, OUT / "benchmark_focus.jsonl") as trace:
        trace.browser_events()
        run_matched(panel, trace, network)


def run_matched(panel, trace, network):
    import platform

    from benchmark_extension import observe, puzzle_fingerprint
    from check_extension_recovery import until

    page = panel.page
    file = OUT / "native_execution_results.json"
    if file.exists():
        data = json.loads(file.read_text())
        assert data["build"] == build() and data["command"][1] == sys.argv[1]
    else:
        seen = set(json.loads((OUT / "excluded.json").read_text()))
        layouts = []
        for slot in range(10):
            n = 4 + slot // 2
            for seed in range(10600000 + 1000 * slot, 10601000 + 1000 * slot):
                chrome.load(page, n, seed)
                fp = puzzle_fingerprint(observe(page).regions)
                if fp not in seen:
                    seen.add(fp)
                    layouts.append(dict(seed=seed, size=n, fingerprint=fp))
                    break
        assert len(layouts) == 10
        data = dict(
            build=build(),
            layouts=layouts,
            episodes=[],
            command=sys.argv,
            platform=platform.platform(),
            browser=page.context.browser.version,
            speed="Fast",
            sampling="42 plus verified moves",
            python=sys.version,
            viewport=page.evaluate("[innerWidth,innerHeight,devicePixelRatio]"),
            panel=panel.js("[innerWidth,innerHeight]"),
            startup_ms=panel.js("Number(document.querySelector('main').dataset.startup)"),
        )
        save("native_execution_results.json", data)
    layouts = data["layouts"]
    episodes = data["episodes"]
    panel.click("Fast")
    for layout in layouts:
        n = layout["size"]
        for mode in MODES:
            if any(e["seed"] == layout["seed"] and e["mode"] == mode for e in episodes):
                continue
            chrome.load(page, n, layout["seed"])
            before = observe(page)
            assert puzzle_fingerprint(before.regions) == layout["fingerprint"] and not before.queens
            page.evaluate("""() => {
              window.audit=[]
              const grid=document.querySelector('[data-testid=puzzle-board]')
              new MutationObserver(()=>audit.push([...grid.children].flatMap(
                (c,i)=>c.dataset.queen==='true'?[i]:[])))
                 .observe(grid,{attributes:true,attributeFilter:['data-revision']})
            }""")
            until(panel, "document.body.innerText.includes('Local Play')")
            panel.select(mode)
            previous = panel.report()["run"]
            if trace:
                trace.before_attempt(len(episodes) + 1, n, mode)
            desktop = foreground()["pid"] == trace.pid
            before_network = len(network.unexpected)
            trace.mark("dispatch_start", seed=layout["seed"])
            start(panel)
            report = panel.wait(
                "COMPLETED", "DEAD_END", "PAUSED", "REJECTED", "STOPPED", "ERROR", seconds=45
            )
            assert report["run"] != previous and report["mode"] == mode
            if trace:
                trace.mark("attempt_stopped", state=report["state"], run=report["run"])
            final = observe(page)
            final.to_board()
            audit = page.evaluate("audit")
            metrics = report["metrics"]
            actions = metrics["actions"]
            mismatch = (
                final.revision != metrics["verified"]
                or before.puzzle_id != final.puzzle_id
                or final.regions != before.regions
                or report.get("mismatch", False)
                or audit != [sorted(actions[: i + 1]) for i in range(len(actions))]
                or sorted(actions) != [r * n + c for r, c in final.queens]
            )
            done = (
                not mismatch and report["state"] == "COMPLETED" and final.status.value == "SOLVED"
            )
            dead = (
                not mismatch
                and report["state"] == "DEAD_END"
                and final.status.value == "DEAD_END"
                and mode in ("rl-greedy", "rl-sampled", "supervised-greedy")
            )
            rejected = report.get("recognitionRejected", False)
            episodes.append(
                dict(
                    **layout,
                    mode=mode,
                    report=report,
                    observed_queens=audit,
                    completed=int(done),
                    neural_dead_end=int(dead),
                    verified=metrics["verified"],
                    recognition_rejected=int(rejected),
                    recognition_errors=len(metrics["rejections"]),
                    agent_failed=int(not (done or dead or rejected)),
                    unexpected_state=int(mismatch),
                    duplicates=len(actions) - len(set(actions)),
                    recovery_attempts=metrics["recaptures"],
                    removals=sum(
                        len(set(a) - set(b)) for a, b in zip(audit, audit[1:], strict=False)
                    ),
                )
            )
            row = episodes[-1]
            trace.classify(row)
            failure = report.get("failure")
            row.update(
                desktop_start=desktop,
                desktop_end=foreground()["pid"] == trace.pid,
                recognized=len(metrics["recognition"]) - len(metrics["rejections"]),
                search_exhaustion=int(failure == "BUDGET_EXHAUSTED"),
                worker_failure=int(failure == "WORKER"),
                model_failure=int(failure == "MODEL"),
                foreground_interruption=int(row["outcome"] == "expected_safety_interruption"),
                agent_failed=int(
                    row["outcome"] == "automation_defect"
                    and failure not in ("BUDGET_EXHAUSTED", "MODEL")
                ),
                unexpected_requests=len(network.unexpected) - before_network,
            )
            save("native_execution_results.json", data)
            save("network_verification.json", network.snapshot())
            print(len(episodes), n, mode, report["state"], metrics["verified"], flush=True)
            if dead and not (OUT / "screenshots/dead-end.png").exists():
                panel.shot("dead-end")
                page.screenshot(path=OUT / "screenshots/dead-end-play.png")
            if not (done or dead):
                panel.shot(f"check-{n}-{mode}")
        save("native_execution_results.json", data)

    assert len(episodes) == 60 and build() == data["build"]
    assert not network.unexpected


if __name__ == "__main__":
    main()

"""Diagnose native Chrome activation and verify the Phase 10B.1 run on Windows."""

import ctypes
import json
import subprocess
import sys
import threading
import time
from ctypes import wintypes

from check_extension_recovery import build, chrome, load, revision, slow
from verify_extension_build import verify

OUT = chrome.ROOT / "experiments/phase10b1"


def foreground():
    user = ctypes.windll.user32
    user.GetForegroundWindow.restype = wintypes.HWND
    hwnd = user.GetForegroundWindow()
    pid = wintypes.DWORD()
    if hwnd:
        user.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    name = ctypes.create_unicode_buffer(128)
    if hwnd:
        user.GetClassNameW(wintypes.HWND(hwnd), name, len(name))
    return dict(hwnd=hwnd, pid=pid.value, window_class=name.value)


def activate_owned_window(pid):
    user = ctypes.windll.user32
    windows = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def collect(hwnd, _):
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(owner))
        name = ctypes.create_unicode_buffer(128)
        user.GetClassNameW(wintypes.HWND(hwnd), name, len(name))
        if owner.value == pid and name.value == "Chrome_WidgetWin_1":
            if user.IsWindowVisible(wintypes.HWND(hwnd)):
                windows.append(hwnd)
        return True

    user.EnumWindows(collect, 0)
    assert len(windows) == 1, windows
    target = wintypes.HWND(windows[0])
    current = ctypes.windll.kernel32.GetCurrentThreadId()
    foreground_thread = user.GetWindowThreadProcessId(wintypes.HWND(foreground()["hwnd"]), None)
    attached = (
        foreground_thread
        and foreground_thread != current
        and user.AttachThreadInput(current, foreground_thread, True)
    )
    try:
        user.SetForegroundWindow(target)
    finally:
        if attached:
            user.AttachThreadInput(current, foreground_thread, False)


class Trace:
    def __init__(self, panel, path):
        self.panel = panel
        self.path = path
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.pid = next(
            p["id"]
            for p in panel.browser.send("SystemInfo.getProcessInfo")["processInfo"]
            if p["type"] == "browser"
        )
        self.window, self.tab = panel.js("""(async()=>{
          const [tab]=await chrome.tabs.query({active:true,currentWindow:true});
          return [tab.windowId,tab.id]
        })()""")
        self.worker_targets = set()

    def mark(self, event, **fields):
        row = dict(
            event=event,
            utc_ms=time.time_ns() // 1_000_000,
            monotonic_ns=time.monotonic_ns(),
            **fields,
        )
        with self.lock, self.path.open("a", encoding="utf8") as out:
            out.write(json.dumps(row) + "\n")

    def sample_desktop(self):
        old = None
        while not self.stop.is_set():
            state = foreground()
            if state != old:
                self.mark("desktop_foreground", **state)
                old = state
            self.stop.wait(0.025)

    def browser_events(self):
        self.panel.js(
            """(()=>{
          const events=window.focusAudit=[];
          const add=(event, fields={})=>events.push({event,utc_ms:Date.now(),...fields});
          chrome.windows.onFocusChanged.addListener(windowId=>add('chrome_focus',{windowId}));
          chrome.tabs.onActivated.addListener(info=>add('tab_activated',info));
          document.addEventListener('visibilitychange',()=>
              add('panel_visibility',{hidden:document.hidden}));
          const report=document.querySelector('main');
          new MutationObserver(()=>add('panel_state',{state:report.dataset.state}))
              .observe(document.querySelector('main'),{attributes:true,attributeFilter:['data-state']});
        })()"""
        )
        browser = self.panel.browser

        def created(params):
            info = params["targetInfo"]
            if info["url"].startswith(f"chrome-extension://{chrome.ID}/"):
                self.worker_targets.add(info["targetId"])
                self.mark("extension_target_created", target=info["targetId"], kind=info["type"])

        def destroyed(params):
            if params["targetId"] in self.worker_targets:
                self.mark("extension_target_destroyed", target=params["targetId"])

        browser.on("Target.targetCreated", created)
        browser.on("Target.targetDestroyed", destroyed)
        browser.send("Target.setDiscoverTargets", {"discover": True})

    def flush_panel(self):
        events = self.panel.js("window.focusAudit.splice(0)")
        for row in events:
            self.mark("panel_observation", observation=row)
        return events

    def activate(self):
        if foreground()["pid"] != self.pid:
            self.mark("activate_test_window", desktop=foreground())
            activate_owned_window(self.pid)
        self.panel.page.wait_for_timeout(350)
        self.require_foreground()

    def __enter__(self):
        self.mark("bound_browser", pid=self.pid, window=self.window, tab=self.tab, build=build())
        self.thread = threading.Thread(target=self.sample_desktop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def require_foreground(self):
        ready = f"""(async()=>{{
          const [tab]=await chrome.tabs.query({{active:true,windowId:{self.window}}});
          return tab?.id==={self.tab} && (await chrome.windows.get({self.window})).focused
            && !document.hidden;
        }})()"""
        deadline = time.monotonic() + 35
        while foreground()["pid"] != self.pid or not self.panel.js(ready):
            if time.monotonic() >= deadline:
                self.flush_panel()
                self.mark(
                    "foreground_timeout", desktop=foreground(), chrome_ready=self.panel.js(ready)
                )
                raise AssertionError("Foreground verification requires the disposable Play window")
            self.panel.page.wait_for_timeout(200)

    def before_attempt(self, attempt, size, mode):
        self.require_foreground()
        self.flush_panel()
        self.mark("attempt_start", attempt=attempt, size=size, mode=mode)

    def classify(self, row):
        classify(row, self.flush_panel())

    @staticmethod
    def counts(episodes):
        names = (
            "completed",
            "neural_policy_dead_end",
            "recognition_rejection",
            "expected_safety_interruption",
            "automation_defect",
        )
        return {"outcomes": {name: sum(e["outcome"] == name for e in episodes) for name in names}}


def classify(row, events):
    report = row["report"]
    actions = report["metrics"]["actions"]
    observed = row["observed_queens"]
    intact = observed == [sorted(actions[: i + 1]) for i in range(len(actions))]
    visibility_stop = report["state"] == "STOPPED" and any(
        e["event"] == "panel_visibility" and e["hidden"] for e in events
    )
    focus_pause = report["state"] == "PAUSED" and report["message"].startswith(
        ("Window changed.", "Focus the Play window", "Active tab changed.")
    )
    row["acknowledged_unverified"] = len(actions) - report["metrics"]["verified"]
    outcomes = (
        ("completed", row["completed"]),
        ("neural_policy_dead_end", row["neural_dead_end"]),
        ("recognition_rejection", row["recognition_rejected"] and intact),
        (
            "expected_safety_interruption",
            (visibility_stop or focus_pause) and intact and not report.get("mismatch"),
        ),
    )
    row["outcome"] = next((name for name, applies in outcomes if applies), "automation_defect")
    if row["duplicates"] or row["removals"]:
        row["outcome"] = "automation_defect"


def diagnose(trace):
    """Run the old console helper and its hidden equivalent on an idle Play tab."""
    process = trace.pid
    command = [
        "powershell.exe",
        "-NoProfile",
        "-Command",
        f"(Get-Process -Id {process}).WorkingSet64",
    ]
    trace.require_foreground()
    for name, flags in (("hidden_helper", subprocess.CREATE_NO_WINDOW), ("legacy_helper", 0)):
        trace.mark(name + "_start")
        with subprocess.Popen(command, stdout=subprocess.PIPE, creationflags=flags) as child:
            trace.mark("helper_spawned", name=name, pid=child.pid)
            output, _ = child.communicate(timeout=12)
            assert child.returncode == 0 and int(output) > 0
        trace.panel.page.wait_for_timeout(500)
        trace.mark(name + "_end", desktop=foreground())
        trace.flush_panel()


def intentional(trace):
    panel = trace.panel
    load(panel.page, 8, 101800)
    trace.require_foreground()
    panel.select("supervised-greedy")
    slow(panel)
    assert revision(panel) == 0
    run = panel.report()["run"]
    trace.mark("intentional_focus_loss")
    second = panel.js("chrome.windows.create({url:'about:blank',focused:true}).then(w=>w.id)")
    try:
        paused = panel.wait("PAUSED")
        assert "Window changed" in paused["message"]
        panel.page.wait_for_timeout(1600)
        assert revision(panel) == 0
    finally:
        panel.js(f"chrome.windows.remove({second})")
    trace.require_foreground()
    panel.page.wait_for_timeout(1000)
    assert panel.report()["run"] == run and panel.report()["state"] == "PAUSED"
    assert revision(panel) == 0
    trace.mark("explicit_resume")
    panel.click("Fast")
    panel.click("Resume")
    result = panel.wait("DEAD_END")
    actions = result["metrics"]["actions"]
    assert result["run"] != run and revision(panel) == result["metrics"]["verified"] == len(actions)
    assert len(set(actions)) == len(actions)
    assert panel.page.get_by_test_id("board-status").get_attribute("data-status") == "DEAD_END"
    trace.flush_panel()
    (OUT / "intentional.json").write_text(
        json.dumps(dict(interrupted=paused, resumed=result, revision_before_resume=0), indent=2),
        encoding="utf8",
    )


def main():
    scenario = sys.argv[1]
    chrome.OUT = OUT

    def check(panel):
        with Trace(panel, OUT / (scenario + "_focus.jsonl")) as trace:
            trace.browser_events()
            trace.activate()
            if scenario == "verify":
                verify(panel, output=OUT, trace=trace, quiet=True)
            elif scenario == "diagnose":
                diagnose(trace)
            elif scenario == "intentional":
                intentional(trace)
            else:
                raise ValueError(scenario)

    chrome.run(check)


if __name__ == "__main__":
    main()

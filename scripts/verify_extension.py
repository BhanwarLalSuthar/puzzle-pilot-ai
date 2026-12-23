"""Windows smoke checks on the real unpacked Chrome side panel in a disposable profile."""

import base64
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extension/dist"
OUT = ROOT / "experiments/phase10a"
if repeat := os.environ.get("PUZZLEPILOT_EXTENSION_RUN"):
    if not repeat.isalnum():
        raise ValueError("Use a simple alphanumeric run name.")
    OUT /= repeat
ID = "joeoecaplfjmgkmfpopjpfoeloelflhp"
URL = "http://127.0.0.1:5173/"


class Panel:
    """Attach CDP to Chrome's native side panel, which is absent from context.pages."""

    def __init__(self, context, page):
        self.page = page
        self.browser = context.browser.new_browser_cdp_session()
        pid = next(
            p["id"]
            for p in self.browser.send("SystemInfo.getProcessInfo")["processInfo"]
            if p["type"] == "browser"
        )
        self.toolbar_command = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "scripts/activate_extension.ps1"),
            str(pid),
        ]
        subprocess.run(self.toolbar_command, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        page.wait_for_timeout(1050)
        target = next(
            i
            for i in self.browser.send("Target.getTargets")["targetInfos"]
            if i["url"] == f"chrome-extension://{ID}/panel.html"
        )
        self.session = self.browser.send("Target.attachToTarget", {"targetId": target["targetId"]})[
            "sessionId"
        ]
        self.replies = {}
        self.seq = 0
        self.browser.on("Target.receivedMessageFromTarget", self.receive)

    def receive(self, msg):
        if msg["sessionId"] == self.session:
            data = json.loads(msg["message"])
            if "id" in data:
                self.replies[data["id"]] = data

    def call(self, method, **params):
        self.seq += 1
        seq = self.seq  # A route callback may issue another command during this wait.
        self.browser.send(
            "Target.sendMessageToTarget",
            dict(
                sessionId=self.session,
                message=json.dumps(dict(id=seq, method=method, params=params)),
            ),
        )
        limit = time.monotonic() + 6
        while seq not in self.replies and time.monotonic() < limit:
            self.page.wait_for_timeout(10)
        reply = self.replies.pop(seq)
        if "error" in reply:
            raise RuntimeError(reply)
        return reply["result"]

    def js(self, code):
        value = self.call(
            "Runtime.evaluate", expression=code, returnByValue=True, awaitPromise=True
        )
        if "exceptionDetails" in value:
            raise RuntimeError(value)
        return value["result"].get("value")

    def click(self, label):
        button = (
            "[...document.querySelectorAll('button')].find(b=>!b.disabled && "
            f"(b.textContent.trim()||b.ariaLabel)==={json.dumps(label)})"
        )
        # Readiness may settle after the page load event. Wait only before
        # dispatch, never retry the click or automatically choose Resume.
        if label in ("Start Agent", "Restart analysis"):
            deadline = time.monotonic() + 5
            while not self.js("!!" + button):
                if time.monotonic() > deadline:
                    raise TimeoutError((label, self.js("document.body.innerText")))
                self.page.wait_for_timeout(80)
        self.js(button + ".click()")

    def select(self, value, index=0):
        self.js(f"""(()=>{{const s=document.querySelectorAll('select')[{index}];
    s.value={json.dumps(value)};
    if (!s.selectedOptions.length || s.selectedOptions[0].disabled) throw Error('Unavailable');
    s.dispatchEvent(new Event('change',{{bubbles:true}}))}})()""")

    def report(self):
        return self.js("JSON.parse(document.querySelector('main').dataset.report)")

    def shot(self, name):
        (OUT / "screenshots").mkdir(exist_ok=True, parents=True)
        (OUT / f"screenshots/{name}.png").write_bytes(
            base64.b64decode(self.call("Page.captureScreenshot")["data"])
        )

    def wait(self, *states, seconds=22):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            r = self.report()
            if r["state"] in states:
                return r
            if r["state"] in ("ERROR", "REJECTED"):
                raise RuntimeError(r)
            self.page.wait_for_timeout(60)
        raise TimeoutError(self.report())


def load(page, n, seed):
    page.goto(f"{URL}?size={n}&seed={seed}")
    page.get_by_test_id("puzzle-board").wait_for()
    page.wait_for_timeout(330)


def smoke(panel):
    print(ascii(panel.js("[innerWidth,innerHeight,document.body.innerText]")))
    panel.shot("idle")
    panel.click("Start Agent")
    print(panel.wait("COMPLETED", "PAUSED", "DEAD_END"))
    panel.shot("completed")


def run(check, *, scale: float | None = None, prepare=None, before_open=None):
    OUT.mkdir(exist_ok=True, parents=True)
    exe = next(
        (Path(os.environ["LOCALAPPDATA"]) / "ms-playwright").glob(
            "chromium-*/chrome-win64/chrome.exe"
        )
    )
    with (
        sync_playwright() as pw,
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile,
    ):
        (Path(profile) / "Default").mkdir()
        (Path(profile) / "Default/Preferences").write_text(
            json.dumps({"extensions": {"pinned_extensions": [ID]}})
        )
        c = pw.chromium.launch_persistent_context(
            profile,
            executable_path=exe,
            headless=False,
            no_viewport=True,
            args=[
                f"--load-extension={EXT}",
                f"--disable-extensions-except={EXT}",
                "--window-size=1480,970",
                "--disable-sync",
                *([f"--force-device-scale-factor={scale}"] if scale else []),
                "--force-renderer-accessibility",
                "--no-first-run",
            ],
        )
        try:
            page = c.pages[0]
            if prepare:
                prepare(c, page)
            load(page, 5, 49)
            if before_open:
                before_open(page)
            panel = Panel(c, page)
            check(panel)
        finally:
            c.close()


if __name__ == "__main__":
    run(smoke)

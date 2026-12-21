"""Observe idle Chrome worker targets without a debugger keeping the worker alive."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from check_extension_recovery import EXT, OUT, ROOT, chrome, record


def verify(profile: Path) -> None:
    exe = next(
        (Path(os.environ["LOCALAPPDATA"]) / "ms-playwright").glob(
            "chromium-*/chrome-win64/chrome.exe"
        )
    )
    (profile / "Default").mkdir()
    (profile / "Default/Preferences").write_text(
        json.dumps({"extensions": {"pinned_extensions": [chrome.ID]}})
    )
    with subprocess.Popen(
        [
            str(exe),
            f"--user-data-dir={profile}",
            f"--load-extension={EXT}",
            f"--disable-extensions-except={EXT}",
            "--remote-debugging-address=127.0.0.1",
            "--remote-debugging-port=0",
            "--force-renderer-accessibility",
            "--no-first-run",
            "--disable-sync",
            "--no-default-browser-check",
            chrome.URL + "?size=5&seed=49",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as browser:
        try:
            time.sleep(5)
            port = int((profile / "DevToolsActivePort").read_text().splitlines()[0])

            def targets():
                with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=3) as response:
                    return {
                        t["url"].split("/")[-1]: t["id"]
                        for t in json.load(response)
                        if t["url"].startswith(f"chrome-extension://{chrome.ID}/")
                    }

            toolbar = [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ROOT / "scripts/activate_extension.ps1"),
                str(browser.pid),
            ]
            subprocess.run(toolbar, check=True)
            time.sleep(2)
            initial = targets()
            assert "worker.js" in initial and "panel.html" in initial, initial
            time.sleep(40)
            idle = targets()
            subprocess.run(toolbar, check=True)
            time.sleep(2)
            after = targets()
            record(
                "unattached_idle", dict(initial=initial, idle=idle, reactivated=after, seconds=40)
            )
            assert "worker.js" in after and after["panel.html"] == initial["panel.html"]
        finally:
            browser.terminate()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        verify(Path(temp))

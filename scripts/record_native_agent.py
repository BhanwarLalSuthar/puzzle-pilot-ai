"""Record Play before the toolbar gesture and pair actual Play/panel frames afterward."""

import base64
import time

import cv2
import numpy as np

from encode_browser_trace import local_encoder
from record_extension import decode, encode
from verify_native_agent import OUT, Monitor, build, chrome, save


class Demo:
    def before_open(self, page):
        self.initial = decode(page.screenshot(type="jpeg", quality=95))
        self.start = time.monotonic()

    def record(self, p):
        folder = OUT / "demo"
        folder.mkdir(exist_ok=True)
        encoder = local_encoder()
        assert encoder
        frames = []
        times = []
        selected = started = False
        p.shot("play-ready")
        while time.monotonic() - self.start < 45:
            left = decode(p.page.screenshot(type="jpeg", quality=93))
            right = decode(
                base64.b64decode(
                    p.call("Page.captureScreenshot", format="jpeg", quality=93)["data"]
                )
            )
            if not frames:
                h = max(left.shape[0], right.shape[0], self.initial.shape[0])
                w = max(left.shape[1] + right.shape[1], self.initial.shape[1])
                blank = np.zeros((h + h % 2, w + w % 2, 3), dtype=np.uint8)
                initial = blank.copy()
                initial[: self.initial.shape[0], : self.initial.shape[1]] = self.initial
                frames.append(cv2.imencode(".jpg", initial)[1].tobytes())
                times.append(0)
                opened = time.monotonic()
            frame = blank.copy()
            frame[: left.shape[0], : left.shape[1]] = left
            frame[: right.shape[0], left.shape[1] : left.shape[1] + right.shape[1]] = right
            frames.append(cv2.imencode(".jpg", frame)[1].tobytes())
            times.append(time.monotonic() - self.start)
            report = p.report()
            if not selected and time.monotonic() - opened > 0.9:
                p.select("supervised-hybrid")
                selected = True
            elif selected and not started and time.monotonic() - opened > 2.1:
                p.click("Start Agent")
                started = True
            if report["state"] == "COMPLETED":
                p.shot("completed")
                p.page.screenshot(path=OUT / "screenshots/completed-play.png")
                break
            assert report["state"] not in ("ERROR", "REJECTED", "PAUSED", "STOPPED"), report
        assert report["state"] == "COMPLETED" and report["metrics"]["verified"] == 5
        save("demo/frames.json", dict(seconds=times, report=report, build=build()))
        encode(encoder, folder / "native-agent.webm", times, frames)
        print("Recorded", len(frames), "frames", times[-1])


if __name__ == "__main__":
    demo = Demo()
    chrome.run(demo.record, prepare=Monitor(False).prepare, before_open=demo.before_open)

"""Record paired Play and side panel frames, using their measured timestamps."""

import base64
import json
import subprocess
import time
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

from encode_browser_trace import local_encoder
from verify_extension import OUT, Panel, run


def decode(raw: bytes):
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def record(panel: Panel) -> None:
    encoder = local_encoder()
    if not encoder:
        raise RuntimeError("The local Playwright FFmpeg is required")
    folder = OUT / "demo"
    folder.mkdir(exist_ok=True, parents=True)
    video = folder / "agent.webm"
    if video.exists():
        raise FileExistsError(video)
    frames = []
    times = []
    page = panel.page
    origin = time.monotonic()
    started = False
    completed = False
    while time.monotonic() - origin < 24:
        left = decode(page.screenshot(type="jpeg", quality=93))
        right = decode(
            base64.b64decode(
                panel.call("Page.captureScreenshot", format="jpeg", quality=93)["data"]
            )
        )
        h = max(left.shape[0], right.shape[0])
        w = left.shape[1] + right.shape[1]
        frame = np.zeros((h + h % 2, w + w % 2, 3), dtype=np.uint8)
        frame[: left.shape[0], : left.shape[1]] = left
        frame[: right.shape[0], left.shape[1] : w] = right
        frames.append(cv2.imencode(".jpg", frame)[1].tobytes())
        t = time.monotonic() - origin
        times.append(t)
        r = panel.report()
        if not started and t >= 0.6:
            panel.click("Start Agent")
            started = True
        if r["state"] == "EXECUTING" and r["metrics"]["verified"] == 2:
            panel.shot("active")
            page.screenshot(path=OUT / "screenshots/active-play.png")
        if r["state"] == "COMPLETED":
            completed = True
            break
    assert completed
    encode(encoder, video, times, frames)
    (folder / "frames.json").write_text(json.dumps(dict(seconds=times, report=r), indent=2))
    print(len(frames), "paired frames", video)


def encode(encoder: Path, video: Path, times: list[float], frames: list[bytes]) -> None:
    command = [
        str(encoder),
        "-loglevel",
        "error",
        "-n",
        "-f",
        "image2pipe",
        "-framerate",
        "10",
        "-vcodec",
        "mjpeg",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libvpx",
        "-b:v",
        "3M",
        "-pix_fmt",
        "yuv420p",
        str(video),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        assert process.stdin is not None
        with process.stdin:
            for tick in range(int((times[-1] + 1) * 10)):
                process.stdin.write(frames[max(0, bisect_right(times, tick / 10) - 1)])
        if process.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    run(record)

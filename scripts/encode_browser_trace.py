"""Encode actual Playwright screencast frames with a locally installed FFmpeg."""

import argparse
import json
import os
import shutil
import subprocess
from bisect import bisect_right
from pathlib import Path
from zipfile import ZipFile


def local_encoder() -> Path | None:
    """Find a system encoder or the existing Playwright Windows binary."""
    command = shutil.which("ffmpeg")
    if command:
        return Path(command)
    if os.name == "nt":
        cache = Path(os.environ["LOCALAPPDATA"]) / "ms-playwright"
        return next(iter(sorted(cache.glob("ffmpeg-*/ffmpeg-win64.exe"), reverse=True)), None)
    return None


def encode(trace: Path, output: Path, encoder: Path) -> int:
    """Sample the last displayed frame at 25 Hz and hold the terminal frame for one second."""
    with ZipFile(trace) as archive:
        events = (json.loads(line) for line in archive.read("trace.trace").splitlines())
        frames = [e for e in events if e["type"] == "screencast-frame"]
        if not frames or len({e["pageId"] for e in frames}) != 1:
            raise ValueError("Expected a single recorded browser page")
        times = [e["timestamp"] for e in frames]
        if times != sorted(times):
            raise ValueError("Out-of-order screencast timestamps")
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(encoder),
            "-loglevel",
            "error",
            "-n",
            "-f",
            "image2pipe",
            "-framerate",
            "25",
            "-vcodec",
            "mjpeg",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libvpx",
            "-b:v",
            "2M",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            assert process.stdin is not None
            with process.stdin:
                for tick in range(0, int(times[-1] - times[0]) + 1001, 40):
                    event = frames[bisect_right(times, times[0] + tick) - 1]
                    key = event["file"] if "file" in event else "resources/" + event["sha1"]
                    process.stdin.write(archive.read(key))
            if process.wait():
                raise RuntimeError("FFmpeg could not encode the local recording")
    return len(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary = local_encoder()
    if binary is None:
        parser.error("No local FFmpeg found")
    print(encode(args.trace, args.output, binary), "source frames")

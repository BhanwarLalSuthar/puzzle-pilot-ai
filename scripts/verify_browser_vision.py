"""Exercise the unpacked diagnostic offline. Labels stay outside Chrome."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from time import perf_counter

from playwright.sync_api import sync_playwright

from verify_browser_models import (
    ACTORS,
    EXT,
    ORIGIN,
    ROOT,
    call,
    memory,
    offline,
    open_page,
    resources,
)

OUT = ROOT / "experiments/phase10d"


def save(name: str, data: object) -> None:
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def read(path: Path):
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def development() -> list[dict]:
    rows = []
    for r in read(ROOT / "datasets/vision/phase9b/development/manifest.json"):
        if (r["positive"] and r["id"].split("-")[2] in ("00", "16")) or r["id"].endswith("-00"):
            folder = "datasets/vision/phase" + r["source"] + "/development/"
            rows.append(dict(r, path=folder + r["id"] + ".png"))
    for r in read(ROOT / "experiments/phase9c/capture_manifest.json")["rows"]:
        if "-00-" in r["id"] or not r["id"].startswith("play"):
            rows.append(
                dict(
                    r,
                    source="9c",
                    positive="regions" in r,
                    path="experiments/phase9c/captures/" + r["id"] + ".png",
                )
            )
    return rows


def process(page, data: bytes, actor: str) -> dict:
    # No metadata or paths cross this boundary. Transfer ownership of the encoded bytes.
    return page.evaluate(
        """async ([encoded,id])=>{
      const bytes=Uint8Array.from(atob(encoded), c=>c.charCodeAt(0)).buffer
      const t=performance.now()
      const result=await diagnostic({op:'image',id,bytes})
      if (bytes.byteLength || result.preview) throw Error('Unexpected buffer ownership')
      result.observation.timing.roundTrip=performance.now()-t
      return result
    }""",
        [base64.b64encode(data).decode(), actor],
    )


def check_freeze() -> None:
    for path, expected in read(OUT / "protocol.json")["hashes"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen input changed: {path}")


def run(mode: str) -> None:
    dev = mode == "development"
    if not dev:
        check_freeze()
        capture = read(OUT / "capture.json")
        assert capture["protocol"] == digest(OUT / "protocol.json")
        assert capture["manifest"] == digest(OUT / "manifest.json")
    elif (OUT / "protocol.json").exists():
        raise ValueError("Preserve frozen development evidence")
    rows = development() if dev else read(OUT / "manifest.json")
    evidence = dict(requests=[], errors=[], offline=True)
    with sync_playwright() as pw, offline(pw, EXT, evidence) as context:
        start = perf_counter()
        page, worker = open_page(context)
        evidence["page_worker_ms"] = (perf_counter() - start) * 1000
        evidence["cold"] = {a: call(page, a, "load") for a in ACTORS}
        if not dev:
            fixture = ROOT / "datasets/vision/phase9a/development/play-4-00-notes.png"
            for actor in ACTORS * 2:
                assert process(page, fixture.read_bytes(), actor)["prediction"]
        with (OUT / (mode + ".jsonl")).open("w" if dev else "x", encoding="utf8") as f:
            for i, row in enumerate(rows):
                path = ROOT / row["path"]
                assert digest(path) == row["sha256"]
                actor = ACTORS[i % 2]
                result = process(page, path.read_bytes(), actor)
                obs = result["observation"]
                if (obs["status"] == "RECOGNIZED") != row["positive"]:
                    print(row["path"], obs.get("reason", "false accept"), flush=True)
                f.write(json.dumps(dict(actor=actor, path=row["path"], **result)) + "\n")
                f.flush()
                if (i + 1) % 40 == 0:
                    print(mode, i + 1, flush=True)
        evidence["requests"].extend(resources(page, worker))
        evidence["memory"] = memory(page, worker)
        evidence["unexpected"] = [u for u in evidence["requests"] if not u.startswith(ORIGIN)]
        save(mode + "_offline.json", evidence)
        assert not evidence["unexpected"] and not evidence["errors"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["development", "evaluation"])
    run(parser.parse_args().mode)

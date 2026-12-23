"""Summarize production panel reports without running inference or changing histories."""

import csv
import io
import json
import sys
import zipfile
from importlib.metadata import version
from statistics import median

from verify_native_agent import MODES, OUT, build, chrome, save


def read(name):
    return json.loads((OUT / name).read_text("utf8"))


def manifest():
    from export_browser_models import identity

    files = build()
    sources = {}
    for actor, row in read("../phase10c/export_manifest.json")["models"].items():
        _, sources[actor] = identity(actor)
        assert row["source"] == sources[actor]
        assert files["models/" + actor + ".onnx"] == row["sha256"]
    archive = io.BytesIO()
    size = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for file in sorted(files):
            z.write(chrome.EXT / file, file)
            size += (chrome.EXT / file).stat().st_size
    save(
        "final_build_manifest.json",
        dict(
            files=files,
            actors=sources,
            bytes=size,
            deflate9_bytes=archive.tell(),
            command="npm.cmd --prefix extension run build",
            versions={k: version(k) for k in ("playwright", "fastapi", "onnx", "torch", "numpy")},
        ),
    )
    print(size, archive.tell())


def summarize():
    data = read("native_execution_results.json")
    assert (
        build()
        == data["build"]
        == read("offline_verification.json")["build"]
        == read("final_build_manifest.json")["files"]
    )
    episodes = data["episodes"]
    assert len(set((e["seed"], e["mode"]) for e in episodes)) == len(episodes) == 60
    from puzzle_pilot.environment import PuzzleBoard
    from puzzle_pilot.generation import puzzle_fingerprint

    assert len({e["report"]["run"] for e in episodes}) == 60
    assert len({e["fingerprint"] for e in episodes}) == 10
    for item in data["layouts"]:
        assert {e["mode"] for e in episodes if e["seed"] == item["seed"]} == set(MODES)
    keys = [
        "capture",
        "decode",
        "recognition",
        "modelAccess",
        "inference",
        "planning",
        "interaction",
        "verification",
        "total",
    ]
    rows = []
    for episode in episodes:
        m = episode["report"]["metrics"]
        if episode["completed"] or episode["neural_dead_end"]:
            observed = episode["report"]["board"]
            assert puzzle_fingerprint(observed["regions"]) == episode["fingerprint"]
            replay = PuzzleBoard(observed["regions"])
            for action in m["actions"]:
                replay.place_queen(*divmod(action, episode["size"]))
            assert replay.status.value == ("SOLVED" if episode["completed"] else "DEAD_END")
            assert sorted(m["actions"]) == observed["queens"]
            assert len(m["actions"]) == episode["verified"]
        rows.append(
            {
                **{k: v for k, v in episode.items() if k not in ("report", "observed_queens")},
                **{k + "_ms": sum(m[k]) if k != "total" else m[k] for k in keys},
            }
        )
    with (OUT / "per_episode.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    results = {}
    for mode in [*MODES, "all"]:
        selected = [r for r in rows if r["mode"] == mode or mode == "all"]
        results[mode] = dict(
            attempts=len(selected),
            median_episode_ms=median(r["total_ms"] for r in selected),
            **{
                k: sum(r[k] for r in selected)
                for k in rows[0]
                if isinstance(rows[0][k], int)
                and k not in ("seed", "size")
                and not k.endswith("_ms")
            },
        )
        print(
            mode,
            results[mode]["completed"],
            results[mode]["neural_dead_end"],
            results[mode]["verified"],
            results[mode]["median_episode_ms"],
        )
    print(results["all"])
    save("summary.json", results)
    timings = {}
    for key in keys:
        seq = [
            v
            for e in episodes
            for v in (
                [e["report"]["metrics"][key]] if key == "total" else e["report"]["metrics"][key]
            )
        ]
        if seq:
            timings[key] = dict(n=len(seq), median_ms=median(seq), max_ms=max(seq))
    live = [
        v
        for e in episodes
        if not e["mode"].endswith("hybrid")
        for v in e["report"]["metrics"]["inference"][
            int(bool(e["report"]["metrics"]["modelAccess"])) :
        ]
    ]
    warm = [v for e in episodes for v in e["report"]["metrics"]["recognition"]][1:]
    network = read("network_verification.json")
    save(
        "performance.json",
        dict(
            startup_ms=data["startup_ms"],
            timings=timings,
            warm_live_median_ms=median(live),
            warm_recognition_median_ms=median(warm),
            cold_models_ms=[v for e in episodes for v in e["report"]["metrics"]["modelAccess"]],
            worker=network["worker"],
            viewport=data["viewport"],
        ),
    )
    print(timings)


if __name__ == "__main__":
    if "manifest" in sys.argv:
        manifest()
    else:
        summarize()

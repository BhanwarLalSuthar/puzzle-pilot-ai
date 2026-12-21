"""Collect 60 matched episodes through the production extension. DOM is for scoring only."""

import csv
import json
import platform
import re
import sys
from hashlib import sha256
from importlib.metadata import version

from verify_extension import EXT, OUT, ROOT, load, run

sys.path.insert(0, str(ROOT / "src"))
from puzzle_pilot.automation.extractor import observe
from puzzle_pilot.generation import puzzle_fingerprint
from puzzle_pilot.search.actors import MODES


def inventory():
    files = [
        *ROOT.glob("datasets/*/puzzles.jsonl"),
        *ROOT.glob("datasets/vision/*/*/manifest.json"),
        ROOT / "experiments/phase8c/puzzle_inventory.json",
        ROOT / "experiments/phase9c/capture_manifest.json",
    ]
    return {
        fp
        for file in files
        if file.is_file()
        for fp in re.findall("[0-9a-f]{64}", file.read_text("utf8"))
    }


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def benchmark(panel):
    page = panel.page
    target = OUT / "benchmark.json"
    failures = OUT / "failure_traces"
    failures.mkdir(exist_ok=True, parents=True)
    hashes = {
        file.name: sha256(file.read_bytes()).hexdigest()
        for file in EXT.rglob("*")
        if file.is_file()
    }
    data = (
        json.loads(target.read_text("utf8"))
        if target.exists()
        else dict(
            command="python scripts/benchmark_extension.py",
            python=sys.version,
            os=platform.platform(),
            versions={
                d: version(d) for d in ("numpy", "torch", "opencv-python", "playwright", "fastapi")
            },
            device="cpu",
            browser=page.context.browser.version,
            viewport=page.evaluate("[innerWidth,innerHeight,devicePixelRatio]"),
            panel=panel.js("[innerWidth,innerHeight]"),
            speed="Fast",
            sampling="42 plus verified moves",
            build=hashes,
            layouts=[],
            episodes=[],
        )
    )
    if data["build"] != hashes:
        raise ValueError("Build changed. Set PUZZLEPILOT_EXTENSION_RUN to a new run name.")
    seen = inventory()
    if not data["layouts"]:
        for n in range(4, 9):
            count = 0
            for seed in range(101000 + n * 100, 101100 + n * 100):
                load(page, n, seed)
                fp = puzzle_fingerprint(observe(page).regions)
                if fp in seen:
                    continue
                seen.add(fp)
                data["layouts"].append(dict(size=n, seed=seed, fingerprint=fp))
                count += 1
                if count == 2:
                    break
            assert count == 2
        save(target, data)
    print("Frozen inventory", [(r["size"], r["seed"]) for r in data["layouts"]])
    panel.click("Fast")
    for item in data["layouts"]:
        n, seed = item["size"], item["seed"]
        for mode in MODES:
            if any(x["mode"] == mode and x["seed"] == seed for x in data["episodes"]):
                continue
            load(page, n, seed)
            initial = observe(page)
            assert puzzle_fingerprint(initial.regions) == item["fingerprint"] and not initial.queens
            page.evaluate("""() => {
      window.audit = [];
      const grid=document.querySelector('[data-testid="puzzle-board"]')
      new MutationObserver(()=>window.audit.push(
        [...grid.children].flatMap((c,i)=>c.dataset.queen==='true'?[i]:[])))
       .observe(grid,{attributes:true,attributeFilter:['data-revision']})
   }""")
            panel.select(mode)
            prev = panel.report()["run"]
            panel.click("Start Agent")
            page.wait_for_timeout(125)
            report = panel.wait(
                "COMPLETED", "DEAD_END", "ERROR", "REJECTED", "PAUSED", "STOPPED", seconds=40
            )
            assert report["run"] != prev
            final = observe(page)
            final.to_board()
            log = page.evaluate("window.audit")
            m = report["metrics"]
            moves = m["actions"]
            removals = sum(len(set(a) - set(b)) for a, b in zip(log, log[1:], strict=False))
            mismatch = (
                log != [sorted(moves[: i + 1]) for i in range(len(moves))]
                or final.revision != m["verified"]
                or sorted(moves) != [r * n + c for r, c in final.queens]
                or report.get("mismatch", False)
                or initial.puzzle_id != final.puzzle_id
                or final.regions != initial.regions
            )
            completed = (
                not mismatch and report["state"] == "COMPLETED" and final.status.value == "SOLVED"
            )
            dead = (
                not mismatch and report["state"] == "DEAD_END" and final.status.value == "DEAD_END"
            )
            rejected = report["state"] == "REJECTED" and report["message"] in (
                "BOARD_NOT_FOUND",
                "GRID_UNCERTAIN",
                "REGION_UNCERTAIN",
                "SYMBOL_UNCERTAIN",
                "INVALID_REGION_STRUCTURE",
                "INVALID_QUEEN_STATE",
                "OBSTRUCTED_BOARD",
            )
            row = dict(
                **item,
                mode=mode,
                outcome=report["state"],
                verified=m["verified"],
                completed=int(completed),
                model_dead_end=int(dead),
                recognition_rejected=int(rejected),
                automation_failed=int(not (completed or dead or rejected)),
                mismatch=int(mismatch),
                removals=removals,
                duplicates=len(moves) - len(set(moves)),
                total_ms=m["total"],
                **{
                    key + "_ms": sum(m[key])
                    for key in (
                        "capture",
                        "recognition",
                        "inference",
                        "planning",
                        "interaction",
                        "verification",
                    )
                },
            )
            data["episodes"].append(dict(**row, report=report, observed_queens=log))
            save(target, data)
            with (OUT / "per_episode.csv").open("w", newline="", encoding="utf8") as out:
                writer = csv.DictWriter(out, fieldnames=list(row), extrasaction="ignore")
                writer.writeheader()
                writer.writerows(data["episodes"])
            if not completed:
                save(failures / f"{seed}-{mode}.json", data["episodes"][-1])
                if dead and not (OUT / "screenshots/dead-end.png").exists():
                    panel.shot("dead-end")
                    page.screenshot(path=OUT / "screenshots/dead-end-play.png")
            print(
                len(data["episodes"]),
                n,
                mode,
                report["state"],
                m["verified"],
                round(m["total"]),
                flush=True,
            )
            if row["automation_failed"]:
                print(ascii(report["message"]))
    assert len(data["episodes"]) == 60


if __name__ == "__main__":
    run(benchmark)

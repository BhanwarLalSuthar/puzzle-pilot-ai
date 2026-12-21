"""Thirty extension episodes on five local regression layouts. Windows, Chrome for Testing."""

import json
import platform
import statistics
import subprocess
import sys
from importlib.metadata import version

from benchmark_extension import MODES, observe, puzzle_fingerprint, save
from check_extension_recovery import OUT, build, chrome, load, start, until


def memory(panel, pid):
    working = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).WorkingSet64"]
    )
    return dict(
        panel_js_bytes=panel.call("Runtime.getHeapUsage")["usedSize"],
        backend_working_set_bytes=int(working),
    )


def verify(panel, *, output=OUT, trace=None, quiet=False):
    page = panel.page
    file = output / "final_build_verification.json"
    # First recorded Phase 10A layout at each size. No new selection or test split.
    layouts = [
        {
            "size": 4,
            "seed": 101400,
            "fingerprint": "d7df56ece2b4321e0f6003c18a1b632891568a595855b411e733e0ed9506ed0a",
        },
        {
            "size": 5,
            "seed": 101500,
            "fingerprint": "dfd2828a0040fd5d518559bea26365c48aadf751cfccea9c60e95104aa2ea679",
        },
        {
            "size": 6,
            "seed": 101600,
            "fingerprint": "7697cb4add50d4c05b2985bac7e0c76aa65a03c8e6f2cd3a238562cba9840883",
        },
        {
            "size": 7,
            "seed": 101700,
            "fingerprint": "cd0f660749263d9a67b1a6ac6ab0b3de00b9ef09610c7bc431b3d32c86656ce9",
        },
        {
            "size": 8,
            "seed": 101800,
            "fingerprint": "9f35958a1e4c3a2e97f5864c60b5854a01f981f155795db0f0b2e2c0fc01e48c",
        },
    ]
    assert len(set(x["fingerprint"] for x in layouts)) == 5
    pid = int(
        subprocess.check_output(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "(Get-NetTCPConnection -LocalPort 8000 -State Listen).OwningProcess",
            ],
            creationflags=subprocess.CREATE_NO_WINDOW if quiet else 0,
        )
    )
    data = (
        json.loads(file.read_text("utf8"))
        if file.exists()
        else dict(
            command="python scripts/verify_extension_build.py",
            device="cpu",
            speed="Fast",
            python=sys.version,
            platform=platform.platform(),
            browser=page.context.browser.version,
            versions={
                d: version(d) for d in ("numpy", "torch", "opencv-python", "fastapi", "playwright")
            },
            sampling="42 plus verified move count",
            viewport=page.evaluate("[innerWidth,innerHeight,devicePixelRatio]"),
            native_panel=panel.js("[innerWidth,innerHeight]"),
            build=build(),
            layouts=layouts,
            episodes=[],
            memory=[],
        )
    )
    assert data["build"] == build() and layouts == data["layouts"]
    episodes = data["episodes"]
    if len(episodes) == 30:
        print("All 30 attempts already recorded.")
        return
    if not trace:
        data["memory"].append(dict(after=len(episodes), pid=pid, **memory(panel, pid)))
    save(file, data)
    panel.click("Fast")
    for layout in layouts:
        n = layout["size"]
        for mode in MODES:
            if any(e["size"] == n and e["mode"] == mode for e in episodes):
                continue
            load(page, n, layout["seed"])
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
            # Never start another attempt in a background window. Leave any
            # interruption during an episode in its original recorded outcome.
            if not trace:
                until(panel, "chrome.windows.getCurrent().then(w=>w.focused)")
            panel.select(mode)
            previous = panel.report()["run"]
            if trace:
                trace.before_attempt(len(episodes) + 1, n, mode)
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
            if trace:
                trace.classify(episodes[-1])
            save(file, data)
            print(len(episodes), n, mode, report["state"], metrics["verified"], flush=True)
            if dead and not (output / "screenshots/dead-end.png").exists():
                panel.shot("dead-end")
                page.screenshot(path=output / "screenshots/dead-end-play.png")
            if not (done or dead):
                panel.shot(f"check-{n}-{mode}")
        if not trace:
            data["memory"].append(dict(after=len(episodes), pid=pid, **memory(panel, pid)))
        save(file, data)
    assert len(episodes) == 30 and data["build"] == build()
    summary = {
        k: sum(row[k] for row in episodes)
        for k in (
            "completed",
            "neural_dead_end",
            "verified",
            "recognition_rejected",
            "recognition_errors",
            "agent_failed",
            "unexpected_state",
            "duplicates",
            "recovery_attempts",
            "removals",
        )
    }
    if trace:
        summary.update(trace.counts(episodes))
    save(output / "reliability.json", dict(episodes=len(episodes), layouts=layouts, **summary))
    print(summary)
    timings = {}
    for key in (
        "capture",
        "recognition",
        "api",
        "inference",
        "modelAccess",
        "planning",
        "dispatch",
        "interaction",
        "verification",
        "total",
    ):
        values = [
            t
            for row in episodes
            for t in (
                [row["report"]["metrics"][key]] if key == "total" else row["report"]["metrics"][key]
            )
        ]
        if values:
            timings[key] = dict(
                n=len(values), median_ms=statistics.median(values), max_ms=max(values)
            )
    save(output / "performance.json", dict(memory=data["memory"], timings=timings))


if __name__ == "__main__":
    chrome.run(verify)

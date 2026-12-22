"""Phase 10E. Record the unpacked extension offline before independent scoring."""

import base64
import json
import platform
import socket
import sys
from importlib.metadata import version
from time import perf_counter

from playwright.sync_api import sync_playwright

from profile_native_vision import PROBE, sample
from verify_browser_models import ACTORS, EXT, ORIGIN, ROOT, call, offline, open_page, resources
from verify_browser_vision import digest, read

OUT = ROOT / "experiments/phase10e"
MODES = [
    "classical",
    "supervised-greedy",
    "rl-greedy",
    "rl-sampled",
    "supervised-hybrid",
    "rl-hybrid",
]
DEV = ROOT / "datasets/vision/phase9a/development/play-4-00-notes.png"
FIXTURES = ROOT / "experiments/phase10c/fixtures.json"


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def fixtures():
    rows = [
        dict(kind=r["kind"], regions=r["regions"], queens=r["queens"], puzzle=r["puzzle"])
        for r in read(FIXTURES)
        if r["kind"] in ("empty", "middle")
        or (r["ordinal"] == 1 and r["kind"] in ("dead", "solved", "single"))
    ]
    assert len({r["puzzle"] for r in rows}) == 100
    for kind, regions, queens in [
        ("multi", [[r] * 4 for r in range(4)], []),
        ("blocked", [[r] * 4 for r in range(4)], [0]),
        ("unsolvable", [[0, 1, 2, 3], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], []),
    ]:
        rows.append(dict(kind=kind, regions=regions, queens=queens, puzzle=kind))
    return rows


def image(page, data, modes):
    return page.evaluate(
        """async ([encoded,modes])=>{
        const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0))
        const results=[]
        for (const solver of modes) {
            const requestId=crypto.randomUUID()
            const buffer=bytes.slice().buffer
            const start=performance.now()
            const result=await nativeRuntime.solveImage(buffer,{solver,requestId})
            result.roundTrip=performance.now()-start
            if (buffer.byteLength || result.requestId!==requestId || nativeRuntime.size)
                throw Error('Transfer, stale reply or pending request')
            results.push(result)
        }
        return results
    }""",
        [base64.b64encode(data).decode(), modes],
    )


def cold(context, evidence):
    evidence["cold"] = {}
    for mode in MODES:
        start = perf_counter()
        page, worker = open_page(context)
        ready = (perf_counter() - start) * 1000
        result = image(page, DEV.read_bytes(), [mode])[0]
        assert result["initial"], result["reason"]
        info = worker.evaluate("({assetRequests,instantiations})")
        evidence["requests"].extend(resources(page, worker))
        if mode == "classical":
            assert not any(info.values()) and result["verified"]
        evidence["cold"][mode] = dict(page_ms=ready, **info, **result["timing"])
        page.close()


def record(context, evidence):
    page, worker = open_page(context)
    worker.evaluate(PROBE)
    memory = evidence["memory"] = {"before": sample(page, worker)}
    data = DEV.read_bytes()
    for _ in range(2):
        image(page, data, MODES)
    memory["warm"] = sample(page, worker)
    with (OUT / "images.jsonl").open("x") as f:
        for i, row in enumerate(read(OUT / "manifest.json")["rows"], 1):
            path = OUT / "captures" / (row["id"] + ".png")
            assert digest(path) == row["sha256"]
            results = image(page, path.read_bytes(), MODES)
            for result in results:
                f.write(json.dumps(dict(id=row["id"], **result), allow_nan=False) + "\n")
            f.flush()
            if i % 22 == 0:
                memory[str(i * 6)] = sample(page, worker)
                print(i, "screenshots", i * 6, "attempts including negatives", flush=True)
    with (OUT / "boards.jsonl").open("x") as f:
        for i, row in enumerate(fixtures()):
            board = {key: row[key] for key in ("regions", "queens")}
            results = page.evaluate(
                """async ([board,modes])=>{
                const original=JSON.stringify(board), results=[]
                for (const solver of modes) {
                    const job={solver,requestId:crypto.randomUUID()}
                    const result=await nativeRuntime.solve(board,job)
                    if (result.requestId!==job.requestId || nativeRuntime.size ||
                        original!==JSON.stringify(board)) throw Error('Invalid request lifecycle')
                    results.push(result)
                }
                return results
            }""",
                [board, MODES],
            )
            f.write(json.dumps(results, allow_nan=False) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(i + 1, "structured inputs", flush=True)
    repeated = []
    for _ in range(10):
        repeated.append(
            [(r["status"], r["placements"], len(r["decisions"])) for r in image(page, data, MODES)]
        )
    assert all(r == repeated[0] for r in repeated)
    evidence["repeated_identical"] = len(repeated) * len(MODES)
    memory["repeated"] = sample(page, worker)
    urls = resources(page, worker)
    evidence["requests"].extend(urls)
    assert all(sum(url.endswith(a + ".onnx") for url in urls) == 1 for a in ACTORS)
    assert len(worker.evaluate("self.instantiations")) == 1
    for actor in ACTORS:
        call(page, actor, "dispose")
    memory["released"] = sample(page, worker)
    assert memory["released"]["opened"] == memory["released"]["closed"]
    assert page.evaluate("nativeRuntime.size") == 0
    with worker.expect_event("close", timeout=5000):
        page.evaluate("nativeRuntime.dispose()")
    page.close()


def controls(context, evidence):
    page, worker = open_page(context)
    page.set_input_files("#capture", DEV)
    page.select_option("#solver", "supervised-hybrid")
    page.click("#solve")
    page.locator("#replay").wait_for()
    assert "SOLVED" in page.inner_text("#summary")
    page.screenshot(path=OUT / "diagnostic.png", full_page=True)
    page.locator("#replay").press("Home")
    assert not page.locator("#board b").count()
    evidence["requests"].extend(resources(page, worker))
    page.close()
    evidence["cancellation"] = {}
    for stage in ("expand", "backtrack", "inference"):
        page, worker = open_page(context)
        if stage == "inference":
            call(page, "V2-D", "load")
        # Hold the synchronous stage briefly so even a 4x4 search cannot finish before dispatch.
        worker.evaluate("""()=> {
          const send=self.postMessage.bind(self)
          self.postMessage=(data,...args)=>{
            send(data,...args)
            if(data.stage && data.stage!=="inference"){
              const end=performance.now()+40;while(performance.now()<end){}
            }
          }
        }""")
        with worker.expect_event("close", timeout=5000):
            result = page.evaluate(
                """async stage=>{
                const board={regions:[0,1,2,3].map(i=>Array(4).fill(i)),queens:[]}
                const solver=stage==='inference'?'supervised-greedy':'classical'
                const job={op:'solve',solver,board,requestId:stage}
                const pending=diagnostic(job,s=>{if (s===stage) nativeRuntime.cancel(stage)})
                const next=nativeRuntime.solve(board,{solver:'classical',requestId:'next'})
                const stopped=await pending, recovered=await next
                return [stopped.status,stopped.placements.length,recovered.verified,
                        nativeRuntime.size]
            }""",
                stage,
            )
        assert result == ["CANCELLED", 0, True, 0], result
        evidence["cancellation"][stage] = result
        page.close()


def regression(context, evidence):
    """Recheck the diagnostic client against the measured worker without new test labels."""
    page, worker = open_page(context)
    worker.evaluate(PROBE)
    board = dict(regions=[[i] * 4 for i in range(4)], queens=[])
    checks = page.evaluate(
        """async board=>{
          const job={solver:'rl-sampled',requestId:'step',options:{seed:0,temperature:2}}
          const step=await nativeRuntime.decide(board,job)
          const rollout=await nativeRuntime.solve(board,job)
          const limit=await nativeRuntime.solve(board,{...job,options:{evaluations:1}})
          const malformed=await nativeRuntime.solveImage(new ArrayBuffer(2),job)
          const pending=nativeRuntime.solve(board,job)
          nativeRuntime.cancel()
          return [step.status,step.decisions[0].action===rollout.decisions[0].action,
                  limit.status,malformed.status,(await pending).status,nativeRuntime.size]
        }""",
        board,
    )
    assert checks == ["ACTION_SELECTED", True, "BUDGET_EXHAUSTED", "INVALID_INPUT", "CANCELLED", 0]
    evidence["checks"] = checks
    page.close()
    page, worker = open_page(context)
    worker.evaluate(PROBE)
    # Simulate a missing local asset with no possible network fallback.
    worker.evaluate("""()=>{const load=fetch;self.fetch=(url,opts)=>
        url.endsWith('V2-D.onnx') ? Promise.reject(Error('missing')) : load(url,opts)}""")
    missing = image(page, DEV.read_bytes(), ["supervised-greedy", "classical"])
    assert missing[0]["status"] == "MODEL_UNAVAILABLE" and missing[1]["verified"]
    evidence["missing_actor"] = missing[0]["reason"]
    evidence["requests"].extend(resources(page, worker))
    page.close()
    page, worker = open_page(context)
    worker.evaluate(PROBE)
    cdp = context.new_cdp_session(page)
    memory = evidence["fixed_input_memory"] = {}
    for i in range(21):
        rows = image(page, DEV.read_bytes(), MODES)
        assert all(r["verified"] and not r["traceTruncated"] for r in rows)
        if i in (0, 5, 10, 15, 20):
            cdp.send("HeapProfiler.collectGarbage")
            memory[str((i + 1) * 6)] = sample(page, worker)
    cdp.detach()
    evidence["requests"].extend(resources(page, worker))
    assert memory["126"]["opened"] == memory["126"]["closed"] == 126
    with worker.expect_event("close", timeout=5000):
        page.evaluate("nativeRuntime.dispose()")
    page.close()


def run():
    check_only = sys.argv[1:] == ["--controls"]
    if not check_only and (OUT / "images.jsonl").exists():
        raise FileExistsError("Preserve existing observations. Use --controls for regression.")
    evidence = dict(
        command=sys.argv,
        system=platform.platform(),
        cpu=platform.processor(),
        versions={k: version(k) for k in ["playwright", "numpy", "torch", "opencv-python"]},
        python=platform.python_version(),
        requests=[],
        errors=[],
        offline=True,
        manifest=digest(OUT / "manifest.json"),
        fixtures=digest(FIXTURES),
        build={p.relative_to(EXT).as_posix(): digest(p) for p in EXT.rglob("*") if p.is_file()},
    )
    for port in (8000, 8001, 8002, 8015):
        with socket.socket() as sock:
            sock.settimeout(0.3)
            assert sock.connect_ex(("127.0.0.1", port)) != 0
    evidence["api_ports_closed"] = [8000, 8001, 8002, 8015]
    with sync_playwright() as pw, offline(pw, EXT, evidence) as context:
        controls(context, evidence)
        if check_only:
            regression(context, evidence)
        else:
            cold(context, evidence)
            print("Controls and cold checks passed", flush=True)
            record(context, evidence)
    evidence["unexpected"] = [u for u in evidence["requests"] if not u.startswith(ORIGIN)]
    save("controls.json" if check_only else "offline_verification.json", evidence)
    assert not evidence["errors"] and not evidence["unexpected"]


if __name__ == "__main__":
    run()

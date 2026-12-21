"""Offline Chrome for Testing integration. No torch, ORT Python or API imports."""

import hashlib
import json
import os
import shutil
import socket
import tempfile
from contextlib import contextmanager
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from verify_extension import EXT, ID, ROOT

OUT = ROOT / "experiments/phase10c"
ACTORS = ("V2-D", "RL-P2")
ORIGIN = f"chrome-extension://{ID}/"
URL = ORIGIN + "diagnostic.html"
# Observe actual instantiation inside the page's dedicated worker. Keep only
# the imported or exported linear memory reference for capacity readings.
PROBE = """() => {
  self.instantiations = []
  self.assetRequests = []
  const fetchAsset = self.fetch.bind(self)
  self.fetch = (input, init) => {
    self.assetRequests.push(new URL(input.url ?? input, self.location.href).href)
    return fetchAsset(input, init)
  }
  for (const key of ['instantiateStreaming','instantiate']) {
    const original = WebAssembly[key]
    WebAssembly[key] = async (...args) => {
      const start = performance.now()
      const result = await original.apply(WebAssembly, args)
      const end = performance.now()
      const instance = result.instance ?? result
      const imports = Object.values(args[1] ?? {}).flatMap(module => Object.values(module))
      self.linear = [...imports,...Object.values(instance.exports)]
          .find(x => x instanceof WebAssembly.Memory)
      self.instantiations.push({key, ms:end-start})
      return result
    }
  }
}"""


def save(name: str, data: object) -> None:
    (OUT / name).write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")


def observable(row: dict) -> dict:
    return {key: row[key] for key in ("regions", "queens")}


@contextmanager
def offline(pw, extension: Path, evidence: dict):
    exe = next(
        (Path(os.environ["LOCALAPPDATA"]) / "ms-playwright").glob(
            "chromium-*/chrome-win64/chrome.exe"
        )
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        context = pw.chromium.launch_persistent_context(
            profile,
            executable_path=exe,
            headless=True,
            offline=True,
            args=[
                f"--load-extension={extension}",
                f"--disable-extensions-except={extension}",
                "--disable-background-networking",
                "--disable-sync",
                "--proxy-server=http://127.0.0.1:1",
                "--proxy-bypass-list=<-loopback>",
                "--host-resolver-rules=MAP * ~NOTFOUND",
            ],
        )
        evidence["chrome"] = context.browser.version
        context.route("http://**/*", lambda route: route.abort())
        context.route("https://**/*", lambda route: route.abort())
        context.on("request", lambda req: evidence["requests"].append(req.url))
        context.on(
            "page", lambda page: page.on("pageerror", lambda e: evidence["errors"].append(str(e)))
        )
        try:
            yield context
        finally:
            context.close()


def open_page(context):
    page = context.new_page()
    with page.expect_worker(timeout=15000) as event:
        page.goto(URL)
    worker = event.value
    assert worker.url.startswith(ORIGIN) and page.evaluate("chrome.runtime.id") == ID
    worker.evaluate(PROBE)
    return page, worker


def call(page: Page, name: str, op: str, **kwargs):
    return page.evaluate("msg => window.diagnostic(msg)", dict(id=name, op=op, **kwargs))


def memory(page, worker) -> dict:
    cdp = page.context.new_cdp_session(page)
    try:
        return dict(
            page_heap=cdp.send("Runtime.getHeapUsage"),
            wasm_capacity_bytes=worker.evaluate("self.linear?.buffer.byteLength ?? null"),
        )
    finally:
        cdp.detach()


def resources(page, worker):
    query = "performance.getEntriesByType('resource').map(entry=>entry.name)"
    return [page.url, worker.url] + page.evaluate(query) + worker.evaluate("self.assetRequests")


def measure(context, rows: list, evidence: dict) -> dict:
    timings = {}
    for name in ACTORS:
        for row in rows:
            if row["kind"] != "empty" or row["ordinal"] != 1:
                continue
            page, worker = open_page(context)
            load = call(page, name, "load")
            assert load == call(page, name, "load")
            result = call(page, name, "measure", board=observable(row), warmups=10, repeats=100)
            assert result["first"]["greedy"] == row["outputs"][name]["greedy"]
            startup = worker.evaluate("self.instantiations")
            assert len(startup) == 1
            timings[f"{name}/{row['size']}"] = dict(load=load, wasm=startup[0], **result)
            urls = resources(page, worker)
            assert sum(u.endswith(name + ".onnx") for u in urls) == 1 and any(
                u.endswith(".wasm") for u in urls
            ), urls
            evidence["requests"].extend(urls)
            evidence["cold_pages"] += 1
            page.close()
            print(name, row["size"], "cold ms", round(load["loadMs"], 2), flush=True)
    return timings


def check(context, rows: list, evidence: dict) -> dict:
    page, worker = open_page(context)
    memory_samples = {"empty": memory(page, worker)}
    # Compare both actors on the same inputs. The browser never receives targets.
    predictions = {}
    traces = {}
    for name in ACTORS:
        page.select_option("#actor", name)
        page.select_option("#size", "7")
        page.locator("button").click()
        page.locator("ol li").first.wait_for()
        page.screenshot(path=OUT / f"{name}.png")
        assert name in page.locator("#summary").inner_text()
        predictions[name] = []
        for start in range(0, len(rows), 40):
            boards = [observable(row) for row in rows[start : start + 40]]
            predictions[name].extend(
                page.evaluate(
                    """async ([id,boards]) => {
              const results=[]
              for (const board of boards) results.push(await diagnostic({id,board,op:'predict'}))
              return results
            }""",
                    [name, boards],
                )
            )
        for row in rows:
            if row["kind"] != "empty" or row["ordinal"] > 2:
                continue
            key = f"{name}/{row['size']}/{row['ordinal']}"
            traces[key] = page.evaluate(
                """async ([id,board]) => {
              for (let i=0; i<=board.regions.length; i++) {
                const {greedy,status}=await diagnostic({id,board,op:'predict'})
                if (greedy===-1) return {moves:board.queens,status}
                board.queens.push(greedy)
              }
              throw Error('Unbounded greedy rollout')
            }""",
                [name, observable(row)],
            )
        memory_samples[name] = memory(page, worker)
        print(name, len(predictions[name]), "Chrome predictions", flush=True)
    for name in ACTORS:
        call(page, name, "dispose")
    memory_samples["released"] = memory(page, worker)
    for name in ACTORS:
        result = call(page, name, "predict", board=observable(rows[0]))
        assert result["logits"] == predictions[name][0]["logits"]
        call(page, name, "dispose")
    urls = resources(page, worker)
    assert all(sum(u.endswith(name + ".onnx") for u in urls) == 2 for name in ACTORS)
    evidence["requests"].extend(urls)
    evidence["dispose_and_reload"] = True
    page.close()
    page, worker = open_page(context)
    for name in ACTORS:
        assert (
            call(page, name, "predict", board=observable(rows[0]))["logits"]
            == predictions[name][0]["logits"]
        )
    evidence["reopened"] = list(ACTORS)
    evidence["requests"].extend(resources(page, worker))
    page.close()
    return dict(predictions=predictions, traces=traces, memory=memory_samples)


def main() -> None:
    path = OUT / "fixtures.json"
    rows = json.loads(path.read_bytes())
    evidence = dict(requests=[], errors=[], cold_pages=0, offline=True, extension=ID, api_ports={})
    for port in (8000, 8001, 8002):
        with socket.socket() as sock:
            sock.settimeout(0.3)
            evidence["api_ports"][port] = sock.connect_ex(("127.0.0.1", port)) == 0
    with sync_playwright() as pw:
        with offline(pw, EXT, evidence) as context:
            timings = measure(context, rows, evidence)
            results = check(context, rows, evidence)
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "missing"
            shutil.copytree(EXT, copy, ignore=shutil.ignore_patterns("V2-D.onnx"))
            with offline(pw, copy, evidence) as context:
                page, worker = open_page(context)
                error = page.evaluate(
                    """() => diagnostic({id:'V2-D',op:'load'}).then(()=>'',String)"""
                )
                assert "Cannot load V2-D.onnx" in error, error
                evidence["missing_resource"] = error
                call(page, "RL-P2", "load")
                evidence["requests"].extend(resources(page, worker))
    evidence["unexpected"] = [u for u in evidence["requests"] if not u.startswith(ORIGIN)]
    save("offline_verification.json", evidence)
    assert not evidence["unexpected"] and not evidence["errors"], evidence
    results.update(
        timings=timings,
        fixtures_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        build={
            p.relative_to(EXT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in EXT.rglob("*")
            if p.is_file()
        },
    )
    (OUT / "chrome.json").write_text(json.dumps(results, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()

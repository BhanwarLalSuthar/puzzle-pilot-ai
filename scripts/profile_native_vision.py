"""Check offline image UI, model reuse, cleanup and failure handling in real Chrome."""

import ctypes
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import Error, sync_playwright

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
from verify_browser_vision import OUT, development, digest, process, read, save

PROBE = """()=>{
    self.opened=0
    self.closed=0
    self.buffers=[]
    const create=self.createImageBitmap.bind(self)
    self.createImageBitmap=async (...args)=>{
        const bitmap=await create(...args)
        self.opened++
        const close=bitmap.close.bind(bitmap)
        bitmap.close=()=>{ close(); if (!bitmap.width) self.closed++ }
        return bitmap
    }
    const proto=OffscreenCanvasRenderingContext2D.prototype
    const read=proto.getImageData
    proto.getImageData=function(...args){
        const pixels=read.apply(this,args)
        self.buffers.push(new WeakRef(pixels.data.buffer))
        return pixels
    }
}"""


def bundle():
    archive = io.BytesIO()
    sizes = {}
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted(EXT.rglob("*")):
            if path.is_file():
                key = path.relative_to(EXT).as_posix()
                z.write(path, key)
                sizes[key] = path.stat().st_size
    old = read(ROOT / "experiments/phase10c/bundle_sizes.json")
    delta = {
        ext: sum(v for k, v in sizes.items() if k.endswith(ext))
        - sum(v for k, v in old["files"].items() if k.endswith(ext))
        for ext in [".js", ".css", ".html", ".wasm", ".onnx"]
    }
    save(
        "bundle_sizes.json",
        dict(
            files=sizes,
            previous=old,
            total_bytes=sum(sizes.values()),
            zip_bytes=archive.tell(),
            delta=delta,
            zip_delta=archive.tell() - old["zip_bytes"],
            template_source_bytes=(ROOT / "extension/src/native/vision/templates.ts")
            .stat()
            .st_size,
            template_packed_bits=2 * 28 * 28,
        ),
    )


def resident(browser):
    """Aggregate Windows working sets across the disposable profile's renderers."""
    cdp = browser.new_browser_cdp_session()
    try:
        processes = cdp.send("SystemInfo.getProcessInfo")["processInfo"]
    finally:
        cdp.detach()
    result = {}
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    for p in processes:
        if p["type"] != "renderer":
            continue
        handle = ctypes.c_void_p(kernel.OpenProcess(0x410, False, p["id"]))
        if handle:
            try:
                # PROCESS_MEMORY_COUNTERS on Win64. Two DWORDs precede eight SIZE_Ts.
                counters = (ctypes.c_size_t * 9)()
                if ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, counters, ctypes.sizeof(counters)
                ):
                    result[p["id"]] = counters[2]
            finally:
                kernel.CloseHandle(handle)
    return result


def sample(page, worker):
    return dict(
        **memory(page, worker),
        renderers=resident(page.context.browser),
        **worker.evaluate("""()=>({opened,closed,
                  live_pixel_buffers:buffers.filter(x=>x.deref()).length,
                  wasm:self.instantiations})"""),
    )


def check(context, evidence):
    row = next(r for r in development() if r["id"] == "play-4-00-notes" and r["source"] == "9a")
    path = ROOT / row["path"]
    assert digest(path) == row["sha256"]
    page, worker = open_page(context)
    worker.evaluate(PROBE)
    data = path.read_bytes()
    samples = {0: sample(page, worker)}
    results = {}
    for i in range(100):
        actor = ACTORS[i % 2]
        result = process(page, data, actor)
        obs, pred = result["observation"], result["prediction"]
        assert obs["queens"] == row["queens"] and obs["notes"] == row["notes"]
        assert pred["logits"] == results.setdefault(actor, pred)["logits"]
        if i + 1 in (2, 10, 25, 50, 75, 100):
            samples[i + 1] = sample(page, worker)
    assert samples[100]["opened"] == samples[100]["closed"] == 100
    assert len(samples[100]["wasm"]) == 1
    evidence["repeated"] = samples
    evidence["fixture"] = row["path"]
    evidence["predictions"] = results
    jpeg = cv2.imencode(
        ".jpg",
        cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )[1].tobytes()
    result = process(page, jpeg, ACTORS[0])
    evidence["jpeg95"] = result["observation"]["status"]
    assert result["prediction"]["features"] == results[ACTORS[0]]["features"]
    assert result["observation"]["notes"] == row["notes"]
    assert [result["observation"][k] for k in ("width", "height")] == row["dimensions"]
    errors = []
    for bad in [b"GIF89a", data[:-1], data[:33] + data[-12:]]:
        try:
            process(page, bad, ACTORS[0])
        except Error as e:
            errors.append(str(e))
    assert len(errors) == 3
    evidence["decode_errors"] = errors
    # Recheck the development sample after packaging changes without reopening evaluation.
    prior = (OUT / "development.jsonl").read_text().splitlines()
    for fixture, line in zip(development(), prior, strict=True):
        old = json.loads(line)
        assert old["path"] == fixture["path"]
        source = ROOT / fixture["path"]
        assert digest(source) == fixture["sha256"]
        current = process(page, source.read_bytes(), old["actor"])
        for record in (old, current):
            record["observation"].pop("timing")
            if record["prediction"]:
                record["prediction"].pop("timing")
        assert current["observation"] == old["observation"]
        assert current["prediction"] == old["prediction"]
    evidence["development_matches"] = len(prior)
    examples = OUT / "annotated_examples"
    examples.mkdir(exist_ok=True)
    for actor in ACTORS:
        page.select_option("#actor", actor)
        page.set_input_files("#capture", path)
        page.locator("button").click()
        page.locator("ol li").first.wait_for()
        assert page.locator("canvas").is_visible()
        assert page.locator("#board span").count() == 16
        assert actor in page.inner_text("#summary")
        page.screenshot(path=examples / (actor + ".png"), full_page=True)
    urls = resources(page, worker)
    assert all(sum(u.endswith(a + ".onnx") for u in urls) == 1 for a in ACTORS)
    evidence["requests"].extend(urls)
    for actor in ACTORS:
        call(page, actor, "dispose")
    evidence["released"] = sample(page, worker)
    page.locator("input[type=reset]").click()
    page.wait_for_function("document.querySelector('canvas').width===0")
    assert page.locator("canvas").is_hidden()
    page.close()


def main():
    bundle()
    evidence = dict(requests=[], errors=[], offline=True)
    evidence["build"] = {
        p.relative_to(EXT).as_posix(): digest(p) for p in EXT.rglob("*") if p.is_file()
    }
    with sync_playwright() as pw:
        with offline(pw, EXT, evidence) as context:
            check(context, evidence)
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "missing"
            shutil.copytree(EXT, copy, ignore=shutil.ignore_patterns("*.wasm"))
            with offline(pw, copy, evidence) as context:
                page, worker = open_page(context)
                error = page.evaluate("()=>diagnostic({id:'V2-D',op:'load'}).then(()=>'',String)")
                assert "WASM initialization failed" in error, error
                evidence["missing_wasm"] = error
                evidence["requests"].extend(resources(page, worker))
    evidence["unexpected"] = [u for u in evidence["requests"] if not u.startswith(ORIGIN)]
    save("offline_verification.json", evidence)
    assert not evidence["unexpected"] and not evidence["errors"]


if __name__ == "__main__":
    main()

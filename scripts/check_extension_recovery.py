"""Native panel fault checks. Use a disposable Chrome for Testing profile only."""

import json
import multiprocessing
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from hashlib import sha256

import verify_extension as chrome
from verify_extension import EXT, ROOT, Panel, load

OUT = ROOT / "experiments/phase10b"
chrome.OUT = OUT


def build():
    return {
        path.relative_to(EXT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in EXT.rglob("*")
        if path.is_file()
    }


def record(name, value):
    path = OUT / "failure_scenarios.json"
    data = json.loads(path.read_text("utf8")) if path.exists() else {}
    data[name] = dict(result=value, build=build()["panel.js"])
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(name, ascii(value), flush=True)


def until(p, js, seconds=6):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if p.js(js):
            return
        p.page.wait_for_timeout(65)
    raise AssertionError((js, p.report(), p.js("document.body.innerText")))


def revision(p):
    return int(p.page.get_by_test_id("puzzle-board").get_attribute("data-revision"))


def start(p):
    until(
        p,
        "!!document.querySelector('.primary:enabled,.controls + .wide + .wide:enabled')",
    )
    p.click("Restart analysis" if p.report()["state"] == "PAUSED" else "Start Agent")
    p.page.wait_for_timeout(100)


def fresh(p):
    if p.report()["state"] == "PAUSED":
        p.click("Stop")
    load(p.page, 5, 49)
    until(p, "!document.querySelector('.primary').disabled")


def slow(p):
    p.click("Slow")
    start(p)
    return p.wait("EXECUTING")


def lifecycle(p):
    page = p.page
    wait = page.wait_for_timeout
    worker = "chrome.runtime.sendMessage('generation')"
    old = p.js(worker)
    slow(p)
    p.call("ServiceWorker.enable")
    p.call("ServiceWorker.stopAllWorkers")
    r = p.wait("PAUSED")
    assert "worker" in r["message"]
    p.shot("worker-paused")
    new = p.js(worker)
    wait(1700)
    assert new != old and revision(p) == 0 and p.report()["state"] == "PAUSED"
    p.click("Resume")
    p.wait("EXECUTING")
    p.click("Stop")
    record("worker_restart", dict(old=old, new=new, revision=revision(p), resume="EXECUTING"))
    slow(p)
    other = page.context.new_page()
    wait(400)
    other.close()
    page.bring_to_front()
    wait(1300)
    assert p.report()["state"] in ("PAUSED", "STOPPED") and revision(p) == 0
    record("switch_tab", p.report()["state"])
    fresh(p)
    slow(p)
    second = p.js("chrome.windows.create({url:'about:blank',focused:true}).then(w=>w.id)")
    wait(1700)
    state = p.report()["state"]
    p.js(f"chrome.windows.remove({second})")
    assert state in ("PAUSED", "STOPPED") and revision(p) == 0
    record("switch_window", state)
    for phase in ("recognition", "execution"):
        fresh(p)
        if phase == "recognition":
            hold(p, "/solve?")
            start(p)
            until(p, "!!window.release")
        else:
            slow(p)
        page.reload()
        page.get_by_test_id("puzzle-board").wait_for()
        if phase == "recognition":
            release(p)
        wait(1700)
        assert p.report()["state"] in ("PAUSED", "STOPPED") and revision(p) == 0
        if p.report()["state"] == "PAUSED":
            assert p.js("document.querySelector('.primary').disabled")
        record("refresh_" + phase, p.report()["state"])
    fresh(p)
    slow(p)
    page.goto(chrome.URL + "#lab")
    wait(1650)
    assert p.js("document.querySelector('.primary').disabled")
    record("navigation_lab", p.report()["state"])
    fresh(p)
    slow(p)
    p.js(
        "chrome.windows.getCurrent().then(w=>setTimeout(()=>chrome.sidePanel.close({windowId:w.id}),100))"
    )
    wait(1800)
    targets = p.browser.send("Target.getTargets")["targetInfos"]
    assert not any(t["url"].endswith("/panel.html") for t in targets)
    p = Panel(page.context, page)
    assert p.report()["state"] == "IDLE" and revision(p) == 0
    record("close_reopen", p.report()["state"])


def reload_extension(p):
    page = p.page
    wait = page.wait_for_timeout
    ui = page.context.new_page()
    ui.goto("chrome://extensions/")
    toggle = ui.locator("extensions-toolbar #devMode")
    if not toggle.evaluate("e=>e.checked"):
        toggle.click()
    wait(650)
    assert toggle.evaluate("e=>e.checked")
    ui.close()
    page.bring_to_front()
    wait(600)
    slow(p)
    p.js("setTimeout(()=>chrome.runtime.reload(),100)")
    wait(3500)
    assert revision(p) == 0
    record("reload_quiescent", revision(p))
    p = Panel(page.context, page)
    assert p.report()["state"] == "IDLE" and revision(p) == 0
    record("reload_extension", p.report()["state"])
    slow(p)
    p.click("Stop")
    assert revision(p) == 0
    record("reactivate_after_reload", p.report()["state"])


def hold(p, path):
    p.js(
        """window.realFetch=window.fetch; window.fetch=async (...args)=>{
      const response=await realFetch(...args)
      if(String(args[0]).includes('"""
        + path
        + """')) await new Promise(resolve=>window.release=resolve)
      return response
    };true"""
    )


def release(p):
    p.js("window.fetch=realFetch;window.release();delete window.release;true")


def permissions(p):
    page = p.page
    p.shot("ready")
    p.click("Settings")
    p.select("Dark", 1)
    p.click("Settings")
    p.shot("dark")
    p.click("Settings")
    p.select("Light", 1)
    p.shot("settings")
    p.click("Settings")
    p.shot("light")
    widths = {}
    for width in (320, 360, 400, 480):
        p.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=700,
            deviceScaleFactor=1,
            mobile=False,
        )
        dims = p.js("[innerWidth,document.documentElement.scrollWidth,document.body.scrollHeight]")
        assert dims[0] == dims[1] == width and dims[2] <= 700
        widths[width] = dims
        p.shot(f"width-{width}")
    p.call("Emulation.clearDeviceMetricsOverride")
    record("panel_widths", widths)
    other = page.context.new_page()
    load(other, 5, 49)
    until(p, "!document.querySelector('.primary').disabled")
    assert p.js("document.querySelector('main').dataset.capture") == "unknown"
    start(p)
    r = p.wait("PAUSED")
    assert r["interruption"] == "capture"
    p.shot("missing-permission")
    p.click("Stop")
    other.wait_for_timeout(700)
    assert p.js("document.querySelector('.primary').disabled")
    subprocess.run(p.toolbar_command, check=True)
    until(p, "document.querySelector('main').dataset.capture==='activated'")
    slow(p)
    assert p.js("document.querySelector('main').dataset.capture") == "verified"
    p.shot("active")
    p.click("Pause")
    p.shot("paused")
    p.click("Take Over")
    p.shot("takeover")
    assert p.report()["state"] == "USER_CONTROL"
    record("toolbar", ["unknown", "denied", "blocked_after_stop", "activated", "verified"])
    other.close()
    page.bring_to_front()
    page.wait_for_timeout(500)
    p.click("Fast")
    start(p)
    p.wait("COMPLETED")
    p.shot("completed")
    record("original_tab", revision(p))


def last_guard(p):
    """Stop after the worker replies but before the adapter can post a placement."""
    p.js("""window.originalSend=chrome.runtime.sendMessage
    chrome.runtime.sendMessage=async (...args)=>{
      const reply=await originalSend(...args)
      if(args[0]==='generation') await new Promise(resolve=>window.releaseGuard=resolve)
      return reply
    };true""")
    p.click("Fast")
    start(p)
    until(p, "!!window.releaseGuard")
    assert p.report()["state"] == "EXECUTING"
    p.click("Stop")
    p.js("chrome.runtime.sendMessage=originalSend;releaseGuard();true")
    p.page.wait_for_timeout(2300)
    assert revision(p) == 0 and p.report()["state"] == "STOPPED"
    assert not p.report()["metrics"]["actions"]
    record("stop_inside_dispatch_guard", revision(p))


def cancellation(p):
    page = p.page
    wait = page.wait_for_timeout
    p.js("""window.realCapture=chrome.tabs.captureVisibleTab
    chrome.tabs.captureVisibleTab=async (...a)=>{
      const png=await realCapture(...a)
      await new Promise(resolve=>window.resumeCapture=resolve)
      return png
    }; true""")
    start(p)
    until(p, "!!window.resumeCapture")
    p.click("Stop")
    p.js("chrome.tabs.captureVisibleTab=realCapture;resumeCapture();true")
    wait(750)
    assert p.report()["state"] == "STOPPED" and revision(p) == 0
    record("stop_capture", revision(p))
    p.select("supervised-greedy")
    hold(p, "/step?")
    start(p)
    until(p, "!!window.release")
    old = p.report()["run"]
    p.click("Stop")
    p.select("classical")
    p.click("Slow")
    p.js("(()=>{const b=document.querySelector('.primary');for(let i=0;i<6;i++)b.click()})()")
    release(p)
    r = p.wait("EXECUTING")
    assert old != r["run"] and revision(p) == 0 and r["mode"] == "classical"
    record("stop_inference_rapid_restart", r["state"])
    p.click("Stop")
    wait(1600)
    assert revision(p) == 0
    record("stop_before_placement", revision(p))
    r = slow(p)
    p.click("Pause")
    row, col = divmod(r["target"], 5)
    cell = page.get_by_test_id(f"cell-{row}-{col}")
    cell.click()
    wait(400)
    p.click("Resume")
    r = p.wait("EXECUTING")
    assert len(r["board"]["queens"]) == 1 and revision(p) == 1
    record("resume_manual", r["board"]["queens"])
    p.click("Pause")
    cell.click()
    wait(400)
    p.click("Resume")
    assert p.wait("EXECUTING")["board"]["queens"] == [] and revision(p) == 2
    record("resume_removal", revision(p))
    p.click("Stop")
    p.click("Fast")
    hold(p, "/observe")
    start(p)
    until(p, "!!window.release")
    p.click("Pause")
    release(p)
    wait(800)
    assert revision(p) == 3 and p.report()["state"] == "PAUSED"
    record("pause_verification", revision(p))
    fresh(p)

    def takeover(route):
        response = route.fetch()
        p.click("Take Over")
        route.fulfill(response=response)

    page.route("**/actions", takeover, times=1)
    start(p)
    p.wait("USER_CONTROL")
    wait(1000)
    assert revision(p) == 1 and "accepted" in p.report()["message"]
    record("pending_takeover", p.report()["message"])
    p.shot("pending-takeover")
    fresh(p)
    slow(p)
    page.get_by_test_id("new-puzzle").click()
    p.wait("PAUSED")
    wait(600)
    p.click("Resume")
    assert "replaced" in p.wait("REJECTED")["message"] and revision(p) == 0
    record("session_change", "rejected")


def serve(entered):
    import uvicorn

    sys.path.insert(0, str(ROOT / "src"))
    if entered is not None:
        from puzzle_pilot.vision.solution import ScreenshotSolver

        original = ScreenshotSolver._solve

        def delayed(*a, **kw):
            entered.set()
            time.sleep(15)
            return original(*a, **kw)

        ScreenshotSolver._solve = delayed
    uvicorn.run("puzzle_pilot.api.app:app", host="127.0.0.1", port=8002, log_level="error")


@contextmanager
def test_api(entered=None):
    api = multiprocessing.Process(target=serve, args=(entered,), daemon=True)
    api.start()
    try:
        for _ in range(180):
            assert api.is_alive()
            with socket.socket() as s:
                s.settimeout(0.25)
                if s.connect_ex(("127.0.0.1", 8002)) == 0:
                    break
            time.sleep(0.1)
        else:
            raise TimeoutError("Disposable API did not start")
        yield
    finally:
        if api.is_alive():
            api.terminate()
        api.join(5)


def backend(p):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 8002))
    p.select("classical")
    p.click("Slow")
    p.click("Settings")
    p.select("8002")
    p.click("Settings")
    until(p, "!!document.querySelector('.retry')")
    assert p.js("document.querySelector('.primary').disabled")
    p.shot("backend-unavailable")
    record("offline", p.js("document.querySelector('[role=status]').innerText"))
    entered = multiprocessing.Event()
    with test_api(entered):
        p.click("Reconnect")
        until(p, "!document.querySelector('.primary').disabled")
        start(p)
        assert entered.wait(12)
    r = p.wait("PAUSED")
    assert revision(p) == 0
    record("interrupt_api", r["message"])
    with test_api():
        p.click("Reconnect")
        until(p, "!document.querySelector('.primary').disabled")
        p.page.wait_for_timeout(900)
        assert revision(p) == 0 and p.report()["state"] == "PAUSED"
        assert p.js("document.querySelector('select').value") == "classical"
        p.click("Resume")
        p.wait("EXECUTING")
        p.click("Stop")
        record("restart_api", p.report()["state"])


def responses(p):
    p.js("window.realFetch=window.fetch;true")
    for name, body, expected in [
        ("busy", "Response.json({error:'BUSY'},{status:503})", "busy"),
        ("malformed", "new Response('not json')", "Malformed"),
        ("version", "Response.json({api_version:'v2'})", "Incompatible"),
        (
            "timeout",
            "new Promise((_,reject)=>args[1].signal.addEventListener('abort',()=>reject(Error())))",
            "timed out",
        ),
    ]:
        p.js(
            "window.fetch=(...args)=>String(args[0]).includes('/solve?')?"
            + body
            + ":realFetch(...args);true"
        )
        start(p)
        r = p.wait("PAUSED", seconds=30)
        assert expected in r["message"] and revision(p) == 0
        record(name, r["message"])
        p.js("window.fetch=realFetch;true")
        p.click("Reconnect")
        until(p, "!document.querySelector('.primary').disabled")
        assert p.report()["state"] == "PAUSED"
        p.click("Stop")
    p.select("supervised-greedy")
    p.js("""window.fetch=async(...args)=>{
      const r=await realFetch(...args)
      if(!String(args[0]).endsWith('capabilities')) return r
      const v=await r.json();v.models={};return Response.json(v)
    };true""")
    start(p)
    p.wait("REJECTED")
    assert p.js(
        "document.querySelector('select').value==='supervised-greedy' && "
        "document.querySelector('.primary').disabled"
    )
    p.select("classical")
    p.click("Fast")
    start(p)
    p.wait("COMPLETED")
    record("missing_exports", dict(fast_solve=revision(p)))


def vision(p):
    page = p.page
    wait = page.wait_for_timeout
    p.click("Fast")
    for zoom in (0.8, 0.9, 1, 1.1, 1.25, 1.5):
        fresh(p)
        p.js(f"chrome.tabs.setZoom({zoom})")
        wait(450)
        if zoom == 1:
            page.get_by_role("button", name="Switch to dark theme").click()
            page.get_by_test_id("cell-1-1").focus()
            page.get_by_test_id("cell-0-0").hover()
        page.get_by_test_id("puzzle-board").evaluate("b=>b.scrollIntoView({block:'center'})")
        wait(500)
        start(p)
        r = p.wait("COMPLETED", "PAUSED", "REJECTED")
        record(
            f"zoom_{zoom}",
            dict(
                actual=p.js("chrome.tabs.getZoom()"),
                viewport=page.evaluate(
                    "[innerWidth,innerHeight,devicePixelRatio,scrollY,document.documentElement.dataset.theme]"
                ),
                state=r["state"],
                message=r["message"],
                moves=revision(p),
            ),
        )
    p.js("chrome.tabs.setZoom(1)")


def overlays(p):
    page = p.page
    wait = page.wait_for_timeout
    p.click("Fast")
    page.evaluate(
        "document.body.style.paddingBottom='1100px';window.scrollTo(0,document.body.scrollHeight)"
    )
    wait(550)
    start(p)
    r = p.wait("PAUSED")
    assert revision(p) == 0
    record("clipped", r["message"])
    page.evaluate("window.scrollTo(0,0)")
    wait(500)
    p.click("Resume")
    p.wait("COMPLETED")
    record("scroll_resume", revision(p))
    fresh(p)
    page.evaluate("""()=>{const layer=document.createElement('div'); layer.id='loading'
    layer.style='position:fixed;inset:0;z-index:99999;background:white'
    layer.textContent='Loading…';document.body.append(layer)}""")
    start(p)
    r = p.wait("PAUSED")
    assert revision(p) == 0 and r["recognitionRejected"] and r["metrics"]["recaptures"] == 3
    p.shot("recognition-uncertainty")
    record("persistent_overlay", r["metrics"]["rejections"])
    p.click("Resume")
    until(p, "JSON.parse(document.querySelector('main').dataset.report).metrics.recaptures>=1")
    page.evaluate("document.getElementById('loading').remove()")
    r = p.wait("COMPLETED")
    record(
        "temporary_overlay",
        dict(recaptures=r["metrics"]["recaptures"], verified=r["metrics"]["verified"]),
    )


def resize(p):
    page = p.page
    slow(p)
    target = page.context.new_cdp_session(page).send("Target.getTargetInfo")["targetInfo"][
        "targetId"
    ]
    win = p.browser.send("Browser.getWindowForTarget", {"targetId": target})
    p.browser.send(
        "Browser.setWindowBounds",
        {"windowId": win["windowId"], "bounds": {"width": win["bounds"]["width"] - 100}},
    )
    r = p.wait("COMPLETED")
    assert r["metrics"]["recaptures"] >= 1
    record("window_resize", r["metrics"]["recaptures"])
    fresh(p)
    original = p.js("innerWidth")
    subprocess.run([*p.toolbar_command, "-Resize"], check=True)
    page.wait_for_timeout(650)
    changed = p.js("innerWidth")
    assert changed > original
    p.click("Fast")
    start(p)
    p.wait("COMPLETED")
    record("panel_resize", [original, changed, revision(p)])


def fixture(p):
    """Independent local DOM with the published Play controls and no React or API."""
    page = p.page
    page.set_content("""<!doctype html><meta charset=utf-8>
      <title>Regional Queens · PuzzlePilot</title>
      <button aria-pressed=false onclick="this.setAttribute('aria-pressed','true')">Queen</button>
      <button data-testid=new-puzzle>Reset fixture</button>
      <output data-testid=board-status data-status=IN_PROGRESS></output>
      <section id=fixture aria-label="Regional Queens board" data-testid=puzzle-board
        data-puzzle-id=local-fixture data-revision=0 aria-busy=false
        style="display:grid;grid-template-columns:repeat(4,60px);width:240px">
      </section>
      <script>
        for(let i=0;i<16;i++){
          const b=document.createElement('button'), r=i>>2, c=i%4
          b.style.height='60px'
          Object.assign(b.dataset,{testid:'cell-'+r+'-'+c,row:r,col:c,queen:'false'})
          b.setAttribute('aria-disabled','false')
          b.onclick=()=>{
            b.dataset.queen=String(b.dataset.queen!=='true')
            b.textContent=b.dataset.queen==='true'?'Q':''
            fixture.dataset.revision++
          }
          fixture.append(b)
        }
      </script>""")
    result = p.js("""(async()=>{
      const [tab]=await chrome.tabs.query({active:true,currentWindow:true})
      const [doc]=await chrome.scripting.executeScript({target:{tabId:tab.id},files:['content.js']})
      const port=chrome.tabs.connect(tab.id,{
        documentId:doc.documentId,name:'pilot:'+crypto.randomUUID()})
      let id=0
      const send=msg=>new Promise(resolve=>{
        const cb=r=>{port.onMessage.removeListener(cb);resolve(r)}
        port.onMessage.addListener(cb)
        port.postMessage({...msg,id:++id})
      })
      const before=(await send({kind:'read'})).page
      await send({kind:'queen',before})
      const target={row:1,col:2,point:[158,119]}
      const first=await send({kind:'place',before,target})
      const stale=await send({kind:'place',before,target})
      const current=(await send({kind:'read'})).page
      const repeat=await send({kind:'place',before:current,target})
      port.disconnect()
      return [before.puzzle,first.error,stale.error,repeat.error,current.revision]
    })()""")
    assert result[:2] == ["local-fixture", None] and result[2] and result[3] and result[4] == 1, (
        result
    )
    assert page.get_by_test_id("cell-1-2").inner_text() == "Q"
    record("independent_fixture", result)


def enlarged(p):
    page = p.page
    target = page.context.new_cdp_session(page).send("Target.getTargetInfo")["targetInfo"][
        "targetId"
    ]
    win = p.browser.send("Browser.getWindowForTarget", {"targetId": target})
    p.browser.send(
        "Browser.setWindowBounds",
        {"windowId": win["windowId"], "bounds": {"height": 1200, "width": 1750}},
    )
    p.js("chrome.tabs.setZoom(1.5)")
    page.wait_for_timeout(850)
    page.get_by_test_id("puzzle-board").evaluate("b=>b.scrollIntoView({block:'center'})")
    page.wait_for_timeout(500)
    p.click("Fast")
    start(p)
    r = p.wait("COMPLETED", "PAUSED", "REJECTED")
    record(
        "enlarged_zoom",
        dict(
            zoom=p.js("chrome.tabs.getZoom()"),
            state=r["state"],
            moves=revision(p),
            viewport=page.evaluate("[innerWidth,innerHeight,devicePixelRatio,scrollY]"),
            message=r["message"],
        ),
    )


def focus_recovery(p):
    """Interrupt a pending neural decision, then explicitly return and resume."""
    page = p.page
    load(page, 8, 101800)
    p.select("supervised-greedy")
    slow(p)
    second = p.js("chrome.windows.create({url:'about:blank',focused:true}).then(w=>w.id)")
    p.wait("PAUSED")
    page.wait_for_timeout(1600)
    assert revision(p) == 0
    p.js(f"chrome.windows.remove({second})")
    p.js("chrome.windows.getCurrent().then(w=>chrome.windows.update(w.id,{focused:true}))")
    until(p, "chrome.windows.getCurrent().then(w=>w.focused)")
    assert p.report()["state"] == "PAUSED"
    p.click("Fast")
    p.click("Resume")
    r = p.wait("DEAD_END", "COMPLETED")
    assert r["state"] == "DEAD_END" and r["metrics"]["verified"] == revision(p)
    assert page.get_by_test_id("board-status").get_attribute("data-status") == "DEAD_END"
    p.shot("dead-end")
    page.screenshot(path=OUT / "screenshots/dead-end-play.png")
    record("manual_focus_recovery", r)


def idle(p):
    """Observe the worker without polling it or using keepalive traffic."""

    def workers():
        return [
            t["targetId"]
            for t in p.browser.send("Target.getTargets")["targetInfos"]
            if t["type"] == "service_worker" and chrome.ID in t["url"]
        ]

    before = workers()
    assert before
    p.page.wait_for_timeout(36500)
    after = workers()
    assert revision(p) == 0 and p.report()["state"] == "IDLE"
    record("idle_worker", dict(before=before, after=after, seconds=36.5))
    slow(p)
    p.click("Stop")
    assert revision(p) == 0


CHECKS = {
    "last_guard": last_guard,
    "focus_recovery": focus_recovery,
    "permissions": permissions,
    "lifecycle": lifecycle,
    "cancellation": cancellation,
    "reload_extension": reload_extension,
    "vision": vision,
    "backend": backend,
    "responses": responses,
    "overlays": overlays,
    "resize": resize,
    "fixture": fixture,
    "enlarged": enlarged,
    "idle": idle,
}

if __name__ == "__main__":
    for item in sys.argv[1:]:
        chrome.run(CHECKS[item], scale=1 if item in ("vision", "enlarged") else None)

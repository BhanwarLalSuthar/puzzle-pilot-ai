"""Test-only stage holds on real work, in a disposable production side panel."""

import json

from check_extension_recovery import build, revision, start, until
from verify_native_agent import OUT, Monitor, attach, chrome, save


def fresh(p):
    chrome.load(p.page, 5, 49)
    p.call("Page.reload")
    p.page.wait_for_timeout(700)
    until(p, "!!document.querySelector('.primary:enabled')")
    p.call("Target.setAutoAttach", autoAttach=True, waitForDebuggerOnStart=False, flatten=False)
    return attach(p, "worker")


def hold(worker, stage):
    # Time-stretch a boundary for a screenshot and cancellation. No changed output.
    signals = []

    def notice(msg):
        if msg["sessionId"] == worker.session:
            event = json.loads(msg["message"])
            if event.get("method") == "Runtime.consoleAPICalled":
                args = event["params"]["args"]
                if args and args[0].get("value") == stage:
                    signals.append(stage)

    worker.browser.on("Target.receivedMessageFromTarget", notice)
    worker.call("Runtime.enable")
    worker.js(
        """(()=>{
      const stage="""
        + json.dumps(stage)
        + """
      const hold=()=>{console.debug(stage);
        const end=performance.now()+1700;while(performance.now()<end){}}
      function once(obj,key){
        const original=obj[key]
        obj[key]=function(...args){
          obj[key]=original
          const result=original.apply(this,args)
          hold()
          return result
        }
      }
      if(stage==='regions') once(Math,'cbrt')
      if(stage==='decode') once(self,'createImageBitmap')
      if(stage==='verification'){
        const create=self.createImageBitmap.bind(self)
        let count=0
        self.createImageBitmap=(...args)=>{
          const pending=create(...args)
          if(++count===2)hold()
          return pending
        }
      }
      if(stage==='corrupt'){
        const original=self.fetch.bind(self)
        self.fetch=(url,init)=>String(url).endsWith('.onnx')
          ?Promise.resolve(new Response(new Uint8Array(100))):original(url,init)
      }
      if(stage==='wasm'){
        const fail=()=>Promise.reject(Error('Simulated WASM initialization failure'))
        WebAssembly.instantiate=WebAssembly.instantiateStreaming=fail
      }
      if(stage==='loading') once(self,'fetch')
      if(stage==='missing') self.fetch=()=>Promise.reject(Error('Missing asset'))
      if(['expand','inference'].includes(stage)){
        const receive=self.onmessage
        self.onmessage=({data})=>receive({data:{...data,progress:true}})
        const send=self.postMessage.bind(self)
        self.postMessage=(data,...args)=>{
          send(data,...args)
          if(data.stage===stage){self.postMessage=send;hold()}
        }
      }
    })()"""
    )

    return signals


def controls(p):
    out = OUT / "controls.json"
    data = json.loads(out.read_text()) if out.exists() else {}

    def record(key):
        data[key] = dict(report=p.report(), revision=revision(p), build=build()["panel.js"])
        save("controls.json", data)
        print(key, data[key]["report"]["state"], data[key]["revision"], flush=True)

    for key, mode, stage, state in [
        ("capture", "classical", None, "CAPTURING"),
        ("decode", "classical", "decode", "RECOGNIZING"),
        ("regions", "classical", "regions", "RECOGNIZING"),
        ("model", "supervised-greedy", "loading", "LOADING"),
        ("neural", "supervised-greedy", "inference", "DECIDING"),
        ("classical", "classical", "expand", "PLANNING"),
        ("hybrid", "rl-hybrid", "expand", "PLANNING"),
        ("delay", "classical", None, "EXECUTING"),
        ("verification", "classical", "verification", "RECOGNIZING"),
    ]:
        if key in data:
            continue
        worker = fresh(p)
        if stage:
            signals = hold(worker, stage)
        if key == "capture":
            p.js("""(()=>{
              const capture=chrome.tabs.captureVisibleTab.bind(chrome.tabs)
              chrome.tabs.captureVisibleTab=async(...args)=>{
                window.capturing=true
                const png=await capture(...args)
                await new Promise(r=>setTimeout(r,1600))
                return png
              }
            })()""")
        p.select(mode)
        if key == "delay":
            p.click("Slow")
        start(p)
        if key == "capture":
            until(p, "window.capturing===true")
        if key == "verification":
            until(
                p,
                "document.querySelector('main').dataset.state==='RECOGNIZING' && "
                "JSON.parse(document.querySelector('main').dataset.report).metrics.actions.length===1",
            )
        else:
            p.wait(state, seconds=9)
        if stage:
            for _ in range(20):
                p.page.wait_for_timeout(50)
                if signals:
                    break
            assert signals == [stage], (stage, p.report())
            assert p.report()["state"] == state
            p.shot(key)
        p.click("Pause" if key == "delay" else "Take Over" if key == "verification" else "Stop")
        p.page.wait_for_timeout(1850)
        assert revision(p) == int(key == "verification")
        assert p.report()["state"] in ("STOPPED", "USER_CONTROL", "PAUSED")
        if key == "verification":
            p.shot("takeover")
        if key == "delay":
            p.shot("paused")
        record(key)
    if "missing" not in data:
        worker = fresh(p)
        hold(worker, "missing")
        p.select("rl-greedy")
        start(p)
        assert p.wait("PAUSED")["failure"] == "MODEL" and revision(p) == 0
        record("missing")
        p.select("classical")
        p.click("Fast")
        p.click("Resume")
        assert p.wait("COMPLETED")["metrics"]["verified"] == 5
        record("resume")
    for failure in ("corrupt", "wasm"):
        if failure in data:
            continue
        worker = fresh(p)
        hold(worker, failure)
        p.select("supervised-greedy")
        start(p)
        r = p.wait("PAUSED")
        assert r["failure"] == "MODEL" and revision(p) == 0
        record(failure)
    if "crash" not in data:
        worker = fresh(p)
        p.click("Slow")
        start(p)
        p.wait("EXECUTING")
        worker.js("setTimeout(()=>{throw Error('test interruption')},50)")
        assert p.wait("PAUSED")["failure"] == "WORKER"
        p.page.wait_for_timeout(1500)
        assert revision(p) == 0
        record("crash")
    if "service" not in data:
        fresh(p)
        p.click("Slow")
        start(p)
        p.wait("EXECUTING")
        p.call("ServiceWorker.enable")
        p.call("ServiceWorker.stopAllWorkers")
        assert "worker" in p.wait("PAUSED")["message"]
        p.page.wait_for_timeout(1500)
        assert revision(p) == 0
        record("service")
    if "rejection" not in data:
        fresh(p)
        p.page.add_style_tag(content=".board{filter:blur(12px)}")
        start(p)
        r = p.wait("PAUSED")
        assert revision(p) == 0 and r["recognitionRejected"] and r["metrics"]["recaptures"] == 3
        p.shot("rejection")
        record("rejection")
    if "prefilled" not in data:
        fresh(p)
        p.click("Slow")
        start(p)
        p.wait("EXECUTING")
        until(p, "JSON.parse(document.querySelector('main').dataset.report).metrics.verified===1")
        p.click("Pause")
        first = p.report()["metrics"]["actions"][0]
        r, c = divmod(first, 5)
        col = (c + 1) % 5
        p.page.get_by_role("button", name="Mark", exact=True).click()
        note = p.page.get_by_test_id(f"cell-{r}-{col}")
        note.click()
        p.page.mouse.move(1, 1)
        p.page.wait_for_timeout(300)
        p.click("Fast")
        p.click("Resume")
        report = p.wait("COMPLETED", "PAUSED")
        assert report["state"] == "COMPLETED" and report["metrics"]["verified"] == 4, report
        assert first in report["board"]["queens"] and report["board"]["notes"] == [r * 5 + col]
        assert note.get_attribute("data-mark") == "true" and revision(p) == 5
        record("prefilled")
    if "dark" not in data:
        fresh(p)
        p.click("Settings")
        p.select("Dark")
        p.click("Settings")
        p.page.wait_for_timeout(300)
        p.shot("dark")
        p.call(
            "Emulation.setDeviceMetricsOverride",
            width=300,
            height=720,
            deviceScaleFactor=1,
            mobile=False,
        )
        p.page.wait_for_timeout(300)
        p.shot("narrow")
        assert p.js("document.documentElement.scrollWidth<=innerWidth")
        record("dark")
    if "tab" not in data:
        p.call("Emulation.clearDeviceMetricsOverride")
        fresh(p)
        p.click("Slow")
        start(p)
        p.wait("EXECUTING")
        other = p.page.context.new_page()
        p.page.wait_for_timeout(1700)
        other.close()
        assert revision(p) == 0 and p.report()["state"] in ("PAUSED", "STOPPED")
        record("tab")
    if "manual" not in data:
        fresh(p)
        p.click("Slow")
        start(p)
        p.wait("EXECUTING")
        p.page.get_by_role("button", name="Mark", exact=True).click()
        p.wait("PAUSED")
        p.page.wait_for_timeout(1600)
        assert revision(p) == 0
        record("manual")
    if "close" not in data:
        fresh(p)
        p.click("Slow")
        start(p)
        pending = p.wait("EXECUTING")
        p.js(
            "setTimeout(async()=>chrome.sidePanel.close({"
            "windowId:(await chrome.windows.getCurrent()).id}),50)"
        )
        p.page.wait_for_timeout(2100)
        assert revision(p) == 0
        reopened = chrome.Panel(p.page.context, p.page)
        assert reopened.report()["state"] == "IDLE"
        data["close"] = dict(
            run=pending["run"],
            revision=0,
            reopened=reopened.report()["state"],
            build=build()["panel.js"],
        )
        save("controls.json", data)
        print("Panel closed and reopened idle")


if __name__ == "__main__":
    chrome.run(controls, prepare=Monitor(False).prepare)

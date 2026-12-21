"""Control, lifecycle and fault checks. Fault injection is confined to disposable test targets."""

import json

from verify_extension import OUT, URL, load, run


def check(panel):
    page = panel.page
    pause = page.wait_for_timeout
    board = page.get_by_test_id("puzzle-board")

    def revision():
        return int(board.get_attribute("data-revision"))

    def fresh():
        load(page, 5, 49)
        # Chrome can finish loading before React has mounted the board.
        for _ in range(50):
            if panel.js("document.body.innerText.includes('Local Play')"):
                return
            pause(100)
        raise TimeoutError("The panel did not recognize the new Play document")

    def start():
        panel.click("Restart analysis" if panel.report()["state"] == "PAUSED" else "Start Agent")
        pause(85)

    def slow():
        panel.click("Slow")
        start()
        return panel.wait("EXECUTING")

    results = {}

    def record(name, value=True):
        results[name] = value
        print(name, ascii(value))
        (OUT / "verification.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8"
        )

    record("native_panel", panel.js("[innerWidth,innerHeight,chrome.runtime.id]"))
    record("browser", page.context.browser.version)
    assert panel.js("!!document.querySelector('.online')")
    panel.shot("idle")
    panel.click("Settings")
    panel.shot("connected")
    panel.select("Dark", 1)
    panel.click("Settings")
    panel.shot("dark")
    panel.click("Settings")
    panel.select("Light", 1)
    panel.click("Settings")
    for width in (320, 360, 400, 480):
        panel.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=740,
            deviceScaleFactor=1,
            mobile=False,
        )
        assert panel.js("[innerWidth,document.documentElement.scrollWidth]") == [width, width]
        panel.shot(f"width-{width}")
    panel.call("Emulation.clearDeviceMetricsOverride")
    record("emulated_panel_widths", [320, 360, 400, 480])
    # Hold the real /step response to exercise cancellation of an outstanding decision.
    panel.select("supervised-greedy")
    panel.js("""window.realFetch=window.fetch; window.fetch=async (...args)=>{
   const response=await realFetch(...args);
   if(String(args[0]).includes('/step?')) await new Promise(resolve=>window.release=resolve);
   return response
 };true""")
    start()
    panel.wait("DECIDING")
    panel.click("Pause")
    panel.wait("PAUSED")
    panel.js("window.fetch=realFetch;window.release?.();true")
    pause(700)
    assert revision() == 0
    record("pause_during_decision")
    panel.select("classical")
    panel.click("Slow")
    panel.click("Resume")
    r = panel.wait("EXECUTING")
    panel.shot("detected")
    panel.click("Pause")
    panel.shot("paused")
    row, col = divmod(r["target"], 5)
    page.get_by_test_id(f"cell-{row}-{col}").click()
    pause(400)
    assert revision() == 1
    panel.click("Fast")
    panel.click("Resume")
    r = panel.wait("COMPLETED")
    assert r["metrics"]["verified"] == 4 and revision() == 5
    panel.shot("completed")
    record("resume_after_manual", r["metrics"]["verified"])
    fresh()
    slow()
    panel.click("Stop")
    pause(1600)
    assert revision() == 0 and panel.report()["state"] == "STOPPED"
    record("stop_before_click")
    slow()
    page.get_by_test_id("cell-0-0").click()
    panel.wait("PAUSED")
    pause(1500)
    assert revision() == 1
    record("manual_interrupt")
    panel.click("Take Over")
    panel.shot("takeover")
    assert panel.report()["state"] == "USER_CONTROL"
    fresh()
    slow()
    page.get_by_test_id("new-puzzle").click()
    panel.wait("PAUSED")
    pause(550)
    panel.click("Resume")
    panel.wait("REJECTED")
    assert revision() == 0
    record("replacement")
    fresh()
    slow()
    other = page.context.new_page()
    pause(350)
    other.close()
    page.bring_to_front()
    pause(350)
    assert revision() == 0 and panel.report()["state"] in ("PAUSED", "STOPPED")
    record("tab_switch", panel.report()["state"])
    slow()
    page.reload()
    board.wait_for()
    pause(650)
    assert revision() == 0 and panel.report()["state"] in ("PAUSED", "STOPPED")
    record("refresh", panel.report()["state"])
    page.goto(URL + "#lab")
    pause(600)
    assert panel.js("document.querySelector('.primary').disabled")
    record("lab_rejected")
    fresh()
    # Deliver a malformed geometry response for one otherwise valid plan.
    panel.js("""window.fetch=async (...args)=>{
   const response=await realFetch(...args);
   if(!String(args[0]).includes('/solve?'))return response;
   const v=await response.json();
   if(v.placements?.length) v.cells[v.placements[0].action].center=[1,1];
   return Response.json(v)
 };true""")
    panel.click("Fast")
    start()
    bad = panel.wait("REJECTED", "PAUSED")
    assert bad["state"] == "REJECTED", bad
    assert revision() == 0 and "target" in bad["message"]
    record("incorrect_geometry", bad["message"])
    panel.js("""window.fetch=async (...args)=>{
      const response=await realFetch(...args)
      if(!String(args[0]).endsWith('/observe'))return response
      const v=await response.json()
      v.existing_queens=[]
      return Response.json(v)
    };true""")
    start()
    bad = panel.wait("ERROR")
    assert revision() == 1 and bad["mismatch"]
    record("wrong_visual_transition", bad["message"])
    fresh()
    panel.js("""window.fetch=async (...args)=>{
   if(String(args[0]).includes('/solve?'))throw TypeError('test offline')
   return realFetch(...args)
 };true""")
    start()
    panel.wait("PAUSED")
    assert revision() == 0
    record("backend_disconnection_injected")
    panel.js("window.fetch=realFetch;true")
    panel.click("Reconnect")
    for _ in range(80):
        if panel.js("!!document.querySelector('.online')"):
            break
        pause(100)

    # Delay the action response until after a handover.
    def hold(route):
        response = route.fetch()
        panel.click("Take Over")
        route.fulfill(response=response)

    page.route("**/actions", hold, times=1)
    start()
    panel.wait("USER_CONTROL")
    pause(900)
    assert revision() == 1 and "accepted" in panel.report()["message"]
    record("dispatched_takeover", panel.report()["message"])
    panel.shot("dispatched-takeover")
    fresh()
    # A window resize invalidates the live position before its planned click.
    slow()
    window = panel.browser.send(
        "Browser.getWindowForTarget",
        {
            "targetId": page.context.new_cdp_session(page).send("Target.getTargetInfo")[
                "targetInfo"
            ]["targetId"]
        },
    )
    width = window["bounds"]["width"]
    panel.browser.send(
        "Browser.setWindowBounds",
        {"windowId": window["windowId"], "bounds": {"width": width - 100}},
    )
    r = panel.wait("COMPLETED")
    assert r["metrics"]["recaptures"] >= 1
    record("native_resize_recaptures", r["metrics"]["recaptures"])
    fresh()
    panel.js("chrome.tabs.setZoom(0.9)")
    pause(500)
    panel.click("Fast")
    start()
    panel.wait("COMPLETED")
    record("zoom_completed", panel.js("chrome.tabs.getZoom()"))
    fresh()
    slow()
    panel.call("Page.reload")
    pause(1800)
    assert panel.report()["state"] == "IDLE" and revision() == 0
    record("panel_reload")
    record("checked", len(results))


if __name__ == "__main__":
    run(check)

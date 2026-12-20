"""Exercise the local Lab in Chrome, saving evidence outside version control."""

import argparse
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from playwright.sync_api import Page, expect

from encode_browser_trace import encode, local_encoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puzzle_pilot.automation.browser import (  # noqa: E402
    DEFAULT_URL,
    BrowserOptions,
    isolated_page,
    launch,
    local_origin,
)


def capture(page: Page, output: Path, name: str, *, full: bool = False) -> None:
    """Check layout at the actual viewport before saving the rendering."""
    page.mouse.move(1, 1)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(250)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    box = page.locator(".position:visible").first.bounding_box()
    assert box and abs(box["width"] - box["height"]) < 1
    page.screenshot(path=output / "screenshots" / f"{name}.png", full_page=full)


def desktop(page: Page, output: Path) -> None:
    """Verify both playback paths and unequal comparison lengths."""

    def click(name: str) -> None:
        page.get_by_role("button", name=name, exact=True).click()

    def select(name: str, value: str) -> None:
        page.get_by_label(name, exact=True).select_option(value)
        page.locator(".position").first.wait_for()

    slider = page.get_by_role("slider")
    expect(page.locator(".selection b")).to_have_text("28.6%")
    capture(page, output, "desktop-ai-lab")
    click("Run")
    expect(slider).to_have_value("1")
    click("Pause")
    click("Next step")
    click("Previous step")
    expect(slider).to_have_value("1")
    click("Next step")
    page.get_by_role("switch").click()
    expect(page.locator(".position button")).to_have_count(0)
    page.get_by_role("switch").click()
    expect(page.locator(".position button")).to_have_count(13)
    capture(page, output, "probability-overlay")
    page.set_viewport_size(dict(width=1366, height=768))
    click("Switch to dark theme")
    capture(page, output, "desktop-dark")
    click("Switch to light theme")
    select("Playback speed", "4")
    click("Resume")
    expect(page.locator(".outcome h2")).to_have_text("Solved")
    capture(page, output, "successful-completion")
    page.set_viewport_size(dict(width=1440, height=900))
    select("Select puzzle", "1")
    slider.press("End")
    expect(page.locator(".outcome h2")).to_have_text("Dead end")
    expect(page.locator(".position .queen")).to_have_count(5)
    click("Previous step")
    click("Next step")
    capture(page, output, "neural-dead-end")
    click("Try another solver")
    slider.press("End")
    expect(page.locator(".outcome h2")).to_have_text("Solved")
    select("Select puzzle", "3")
    click("Search exploration")
    for _ in range(50):
        if page.locator("[data-removed=true]").count():
            break
        click("Next step")
    expect(page.locator(".event h2")).to_have_text("Backtrack")
    capture(page, output, "search-exploration")
    click("Previous step")
    expect(page.locator(".event h2")).to_have_text("Failed branch")
    capture(page, output, "failed-branch")
    click("Solution playback")
    for mode in ("rl-hybrid", "classical", "rl-greedy", "rl-sampled"):
        select("Solver", mode)
        if mode == "classical":
            expect(page.get_by_role("switch")).to_have_count(0)
            capture(page, output, "classical")
        if mode == "rl-sampled":
            page.get_by_label("Temperature").fill("2")
            page.get_by_label("Sampling seed").fill("44")
            click("Apply")
            selected = page.locator("[data-selected=true]")
            before = selected.get_attribute("aria-label")
            click("Next step")
            click("Previous step")
            assert selected.get_attribute("aria-label") == before
            capture(page, output, "sampled", full=True)
        slider.press("End")
        expect(page.locator(".outcome h2")).to_have_text(
            "Dead end" if mode == "rl-sampled" else "Solved"
        )
    select("Solver", "supervised-greedy")
    select("Select puzzle", "2")
    click("Compare")
    slider.press("End")
    click("Previous step")
    expect(page.locator(".lane-title span")).to_have_text(["Paused", "Dead end"])
    click("Next step")
    expect(page.locator(".lane-title span")).to_have_text(["Solved", "Dead end"])
    expect(page.locator(".position .queen")).to_have_count(11)
    capture(page, output, "side-by-side-comparison")
    select("Solver 2", "supervised-hybrid")
    select("Solver 1", "classical")
    slider.press("End")
    expect(page.locator(".lane-title span")).to_have_text(["Solved", "Solved"])


def mobile(page: Page, output: Path, name: str) -> None:
    """Use touch input, including both comparison tabs and a return to Play."""
    page.get_by_label("Select puzzle").select_option("2")
    step = page.get_by_role("button", name="Next step")
    step.tap()
    step.tap()
    if name == "narrow":
        page.get_by_label("Switch to dark theme").tap()
    capture(page, output, name + "-ai-lab", full=True)
    inspector = page.get_by_role("button", name="Decision inspector")
    inspector.tap()
    expect(page.locator(".details")).to_be_hidden()
    inspector.tap()
    page.get_by_role("button", name="Compare").tap()
    step.tap()
    page.get_by_role("button", name="Reinforcement AI", exact=True).tap()
    expect(page.locator(".lane-title:visible strong")).to_have_text("Reinforcement AI")
    capture(page, output, name + "-comparison", full=True)
    page.get_by_role("link", name="Play").tap()
    page.get_by_test_id("cell-0-0").tap()
    expect(page.get_by_test_id("queen-count")).to_have_text("1 of 6")
    page.get_by_test_id("undo").tap()
    expect(page.get_by_test_id("queen-count")).to_have_text("0 of 6")


def demonstration(page: Page, output: Path) -> None:
    """Encode actual timestamped frames using the existing Phase 8C helper."""
    encoder = local_encoder()
    if not encoder:
        print("No local encoder. Skipping video.")
        return
    trace = output / "demo.zip"
    page.get_by_label("Select puzzle").select_option("2")
    page.get_by_role("slider").wait_for()
    page.context.tracing.start(screenshots=True)
    page.get_by_role("button", name="Run", exact=True).click()
    page.get_by_role("button", name="Replay", exact=True).wait_for()
    page.wait_for_timeout(850)
    page.get_by_role("button", name="Compare").click()
    page.get_by_label("Playback speed").select_option("2")
    page.get_by_role("button", name="Run", exact=True).click()
    page.get_by_role("button", name="Replay", exact=True).wait_for()
    page.wait_for_timeout(400)
    page.context.tracing.stop(path=trace)
    print(encode(trace, output / "demo.webm", encoder), "recorded frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/phase8d")
    args = parser.parse_args()
    options = BrowserOptions(url=args.url)
    url = local_origin(options.url) + "/#lab"
    output = args.output
    if (output / "screenshots/desktop-ai-lab.png").exists() or (output / "demo.zip").exists():
        output /= datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(output, flush=True)
    with launch(options) as browser:
        with isolated_page(browser, options) as page:
            page.goto(url)
            desktop(page, output)
            if args.video:
                page.reload()
                demonstration(page, output)
        for w, h, name in [(768, 1024, "tablet"), (390, 844, "mobile"), (360, 800, "narrow")]:
            with isolated_page(browser, replace(options, width=w, height=h, mobile=True)) as page:
                page.goto(url)
                mobile(page, output, name)
        print("Verified six solvers and five viewports in Chrome", browser.version)


if __name__ == "__main__":
    main()

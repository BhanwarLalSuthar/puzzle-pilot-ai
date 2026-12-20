"""Capture a grouped, seeded Play corpus. This producer never imports the detector."""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import Browser, Page, expect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puzzle_pilot.automation.browser import (  # noqa: E402
    DEFAULT_URL,
    BrowserOptions,
    isolated_page,
    launch,
    local_origin,
    open_app,
    tool,
)
from puzzle_pilot.automation.extractor import observe  # noqa: E402
from puzzle_pilot.generation import puzzle_fingerprint  # noqa: E402
from puzzle_pilot.solvers import BacktrackingSolver  # noqa: E402

VIEWS = [(1440, 900), (1366, 768), (1024, 768), (768, 1024), (390, 844), (360, 800)]
STATES = ("empty", "partial", "notes", "near")
NEGATIVES = ("cropped", "dialog", "comparison", "loading", "absent", "unrelated")
DATA = ROOT / "datasets/vision/phase9a"
REPORT = ROOT / "experiments/phase9a"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render(page: Page, view: tuple[int, int], dark: bool, zoom: float) -> None:
    """Emulate display density independently of layout zoom."""
    page.emulate_media(reduced_motion="reduce")
    width, height = view
    page.set_viewport_size(dict(width=width, height=height))
    if page.evaluate("document.documentElement.dataset.theme === 'dark'") != dark:
        page.locator(".theme").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark" if dark else "light")
    page.evaluate("z => {document.documentElement.style.zoom=z}", zoom)
    page.evaluate("document.fonts.ready")
    page.mouse.move(1, 1)


def capture(
    page: Page,
    key: str,
    state: str,
    seed: int | None = None,
    fingerprint: str | None = None,
    scroll: int = 0,
) -> tuple[dict, bytes]:
    page.evaluate("y=>window.scrollTo(0,y)", scroll)
    meta = page.evaluate("""() => {
        const rect = e => {
            const {left,top,right,bottom} = e.getBoundingClientRect()
            return [left,top,right,bottom]
        }
        return {theme:document.documentElement.dataset.theme, viewport:[innerWidth,innerHeight],
          dpr:devicePixelRatio, zoom:Number(document.documentElement.style.zoom||1),
          scroll:[scrollX,scrollY], boards:[...document.querySelectorAll('.board')].map(b=>({
            outer:rect(b),cells:[...b.children].map(rect)
          }))}
    }""")
    image = cv2.imdecode(
        np.frombuffer(page.screenshot(animations="disabled"), np.uint8), cv2.IMREAD_COLOR
    )
    h, w = image.shape[:2]
    scale = meta["dpr"]
    assert all(abs(a - b * scale) <= 1 for a, b in zip((w, h), meta["viewport"], strict=True)), (
        w,
        h,
        meta["viewport"],
        scale,
    )
    boards = meta.pop("boards")
    for board in boards:
        board["outer"] = [v * scale for v in board["outer"]]
        board["cells"] = [[v * scale for v in cell] for cell in board["cells"]]
        board["centers"] = [[(x + r) / 2, (y + b) / 2] for x, y, r, b in board["cells"]]
    size = round(len(boards[0]["cells"]) ** 0.5) if boards else None
    assert len(boards) == (2 if state == "comparison" else int(fingerprint is not None))
    if state == "cropped":
        _, y, _, bottom = boards[0]["outer"]
        h = round(bottom - (bottom - y) * (0.05 + 0.06 * (seed % 6)))
        image = image[:h]
        assert h == image.shape[0]
    else:
        for board in boards:
            x, y, r, b = board["outer"]
            assert 0 < x < r < w and 0 < y < b < h, (key, meta, board["outer"])
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return dict(
        id=key,
        state=state,
        positive=state in STATES,
        seed=seed,
        fingerprint=fingerprint,
        size=size,
        dimensions=[w, h],
        scale=[scale, scale],
        boards=boards,
        sha256=digest(encoded.tobytes()),
        **meta,
    ), encoded.tobytes()


def play(browser: Browser, options: BrowserOptions, n: int, k: int, used: set[str]) -> list:
    with isolated_page(
        browser, options, device_scale_factor=(1, 1.25, 1.5, 2)[(k + n) % 4]
    ) as page:
        page.emulate_media(reduced_motion="reduce")
        for attempt in range(100):
            seed = 9100000 + n * 10000 + k * 100 + attempt
            open_app(page, options, n, seed)
            initial = observe(page)
            fp = puzzle_fingerprint(initial.regions)
            if fp not in used:
                break
        else:
            raise ValueError("Exhausted fresh layout seeds")
        actions = BacktrackingSolver().solve(initial.to_board()).actions
        assert len(actions) == n
        batch = []
        for i, state in enumerate(STATES):
            if i == 3:
                tool(page, "Mark").click()
                for r, c in observe(page).notes:
                    page.get_by_test_id(f"cell-{r}-{c}").click()
                tool(page, "Queen").click()
            if i in (1, 3):
                for action in actions[len(observe(page).queens) : n // 2 if i == 1 else n - 1]:
                    before = observe(page)
                    page.get_by_test_id(f"cell-{action.row}-{action.col}").click()
                    after = observe(page, previous=before)
                    assert after.revision == before.revision + 1 and not after.alert
            if i == 2:
                tool(page, "Mark").click()
                for a in actions[n // 2 :]:
                    page.get_by_test_id(f"cell-{a.row}-{a.col}").click()
                assert len(observe(page).notes) == n - n // 2
                tool(page, "Queen").click()
            assert len(observe(page).queens) == (0, n // 2, n // 2, n - 1)[i]
            view = VIEWS[(k + 2 * i + n) % 6]
            render(
                page,
                view,
                bool((k + i + n) % 2),
                (0.9, 1, 1.05)[(k // 2 + i + n) % 3],
            )
            batch.append(
                capture(page, f"play-{n}-{k:02}-{state}", state, seed, fp, (k * 13 + i * 17) % 65)
            )
        return batch


def negative(browser: Browser, options: BrowserOptions, kind: str, k: int, used: set[str]) -> list:
    with isolated_page(browser, options, device_scale_factor=(1, 1.25, 1.5, 2)[k % 4]) as page:
        view = VIEWS[k % 6]
        origin = local_origin(options.url)
        seed = fp = None
        if kind == "unrelated":
            page.set_viewport_size(dict(width=view[0], height=view[1]))
            page.set_content(f"""<html data-theme="{"dark" if k % 2 else "light"}">
            <body style="color-scheme:{"dark" if k % 2 else "light"};
                 background:Canvas;color:CanvasText">
            <h1>Local timetable</h1><table border="1" cellpadding="{8 + k}">
            {"".join("<tr>" + "<td>Room</td>" * (4 + k % 5) + "</tr>" for _ in range(7))}
            </table>""")
        else:
            if kind in ("loading", "absent"):
                # Keep the real initial request pending or simulate service outage.
                page.route(
                    origin + "/api/puzzles",
                    lambda route: route.abort() if kind == "absent" else None,
                )
                open_app(page, options, 4 + k % 5, 9300000 + k)
                page.locator(
                    ".placeholder " + (".spin" if kind == "loading" else "button")
                ).wait_for()
            elif kind == "comparison":
                view = VIEWS[k % 2]
                seed = 9400000 + k
                page.route(
                    origin + "/api/puzzles",
                    lambda route: route.continue_(post_data=json.dumps({"size": 6, "seed": seed})),
                )
                page.goto(origin + "/#lab")
                page.get_by_role("button", name="Compare").click()
                page.locator(".lane .position").nth(1).wait_for()
                regions = page.locator(".position").first.evaluate(
                    "b=>Array.from(b.children,c=>Number(c.dataset.region))"
                )
                fp = puzzle_fingerprint(np.array(regions).reshape(6, 6))
                assert fp not in used
            else:
                for attempt in range(100):
                    seed = 9200000 + NEGATIVES.index(kind) * 10000 + k * 100 + attempt
                    open_app(page, options, 4 + k % 5, seed)
                    fp = puzzle_fingerprint(observe(page).regions)
                    if fp not in used:
                        break
                assert fp not in used
            render(page, view, bool((k + k // 2) % 2), 1)
            if kind == "dialog":
                page.locator(".help").click()
                page.locator("dialog[open]").wait_for()
        return [capture(page, f"{kind}-{k:02}", kind, seed, fp)]


def validate(rows: list[dict]) -> None:
    """Require unique images and keep entire canonical groups in one split."""
    groups = {}
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated screenshot")
    for row in rows:
        fp = row["fingerprint"]
        if fp and groups.setdefault(fp, row["split"]) != row["split"]:
            raise ValueError("Canonical layout crosses splits")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()
    options = BrowserOptions(url=args.url, timeout_ms=20000)
    REPORT.mkdir(parents=True, exist_ok=True)
    if (REPORT / "dataset_summary.json").exists():
        raise FileExistsError("Preserve the completed dataset")
    rows = []
    with launch(options) as browser:
        for item in [*range(4, 9), *NEGATIVES]:
            count = 20 if isinstance(item, int) else 10
            for k in range(count):
                split = "development" if k < count * 4 // 5 else "evaluation"
                folder = DATA / split
                folder.mkdir(parents=True, exist_ok=True)
                receipt = folder / f"{item}-{k:02}.json"
                if receipt.exists():
                    batch = json.loads(receipt.read_text())
                else:
                    used = {r["fingerprint"] for r in rows}
                    collect = play if isinstance(item, int) else negative
                    batch = []
                    for row, data in collect(browser, options, item, k, used):
                        row["split"] = split
                        batch.append(row)
                        (folder / (row["id"] + ".png")).write_bytes(data)
                    validate(rows + batch)
                    receipt.write_text(json.dumps(batch))
                rows.extend(batch)
            print(item, len(rows), "screenshots", flush=True)
        validate(rows)
        summary = dict(
            browser=browser.version,
            command=sys.argv,
            python=platform.python_version(),
            playwright=version("playwright"),
            opencv=cv2.__version__,
            numpy=np.__version__,
        )
    for split in ("development", "evaluation"):
        subset = [r for r in rows if r["split"] == split]
        manifest = DATA / split / "manifest.json"
        manifest.write_text(json.dumps(subset))
        summary[split] = dict(
            sha256=digest(manifest.read_bytes()),
            images=len(subset),
            positive_layouts=len({r["fingerprint"] for r in subset if r["positive"]}),
            counts={
                field: Counter(str(r[field]) for r in subset if r["positive"])
                for field in ("size", "theme", "viewport", "dpr", "zoom", "state")
            },
            negative=Counter(r["state"] for r in subset if not r["positive"]),
        )
    (REPORT / "dataset_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Build recognition-v1 from Play. No detector or recognition imports."""

import argparse
import json
import platform
import re
import sys
from collections import Counter
from importlib.metadata import version

import cv2
import numpy as np

from collect_vision_dataset import DATA as OLD
from collect_vision_dataset import (
    ROOT,
    STATES,
    VIEWS,
    BacktrackingSolver,
    Browser,
    BrowserOptions,
    Page,
    capture,
    digest,
    isolated_page,
    launch,
    observe,
    open_app,
    puzzle_fingerprint,
    tool,
    validate,
)

DATA = ROOT / "datasets/vision/phase9b"
REPORT = ROOT / "experiments/phase9b"
NEW_STATES = (*STATES, "one_wrong", "dead_end")


def labels(page: Page) -> dict:
    obs = observe(page)
    board = obs.to_board()
    notes = np.zeros_like(board.queens)
    for point in obs.notes:
        notes[point] = True
    return dict(
        regions=obs.regions,
        queens=board.queens.tolist(),
        notes=notes.tolist(),
        status=obs.status.value,
    )


def cell(page: Page, point: tuple[int, int]):
    return page.get_by_test_id(f"cell-{point[0]}-{point[1]}")


def toggle(page: Page, point: tuple[int, int]) -> None:
    before = observe(page)
    cell(page, point).press("Enter")
    after = observe(page, previous=before)
    assert after.revision == before.revision + 1
    assert not after.alert or after.to_board().is_dead_end()


def display(page: Page, view: tuple[int, int], dark: bool, zoom: float) -> None:
    page.set_viewport_size(dict(width=view[0], height=view[1]))
    if page.evaluate("document.documentElement.dataset.theme === 'dark'") != dark:
        page.locator(".theme").press("Enter")
    page.evaluate("z=>{document.documentElement.style.zoom=z}", zoom)
    page.evaluate("document.fonts.ready")
    page.mouse.move(1, 1)


def layout(browser: Browser, opts: BrowserOptions, n: int, k: int, used: set, old: dict) -> list:
    """Replay original dev positions for DOM sidecars. New slots get two extra states."""
    prior = k < 16
    with isolated_page(browser, opts, device_scale_factor=(1, 1.25, 1.5, 2)[(n + k) % 4]) as page:
        page.emulate_media(reduced_motion="reduce")
        for attempt in range(100):
            seed = old["empty"]["seed"] if prior else 9600000 + n * 10000 + 100 * k + attempt
            open_app(page, opts, n, seed)
            initial = observe(page)
            fp = puzzle_fingerprint(initial.regions)
            if prior or fp not in used:
                break
        else:
            raise ValueError("No fresh layout for slot")
        path = [(a.row, a.col) for a in BacktrackingSolver().solve(initial.to_board()).actions]
        assert len(path) == n
        wrong = next(p for p in initial.to_board().get_valid_moves() if p not in path)
        batch = []
        for i, state in enumerate(STATES if prior else NEW_STATES):
            if state in ("partial", "near"):
                if state == "near":
                    tool(page, "Mark").press("Enter")
                    for point in observe(page).notes:
                        cell(page, point).press("Enter")
                    tool(page, "Queen").press("Enter")
                stop = n // 2 if state == "partial" else n - 1
                for p in path[observe(page).count : stop]:
                    toggle(page, p)
            elif state == "notes":
                tool(page, "Mark").press("Enter")
                for p in path[n // 2 :]:
                    cell(page, p).press("Enter")
                tool(page, "Queen").press("Enter")
                assert len(observe(page).notes) == n - n // 2
            elif state == "one_wrong":
                before = observe(page)
                page.get_by_test_id("reset").press("Enter")
                assert not observe(page, previous=before).count
                toggle(page, wrong)
            elif state == "dead_end":
                board = observe(page).to_board()
                while moves := board.get_valid_moves():
                    toggle(page, moves[0])
                    board.place_queen(*moves[0])
                assert board.is_dead_end()
            truth = labels(page)
            if prior:
                row = old[state]
                assert row["fingerprint"] == fp and row["size"] == n
                batch.append((dict(row, **truth, source="9a"), None))
                continue
            display(
                page, VIEWS[(k + n + i) % 6], bool((k + i + n) % 2), (0.9, 1, 1.05)[(k + i) % 3]
            )
            if state in ("partial", "notes", "one_wrong", "dead_end"):
                selected = {
                    "partial": path[0],
                    "notes": path[-1],
                    "one_wrong": wrong,
                    "dead_end": wrong,
                }[state]
                cell(page, selected).focus()
                if state == "dead_end":
                    page.keyboard.down("Space")
            else:
                tool(page, "Queen").focus()
            if state in ("partial", "notes", "near"):
                cell(page, path[1]).hover()
            effects = page.locator(".board .cell").evaluate_all("""cells=>Object.fromEntries(
                ['focus-visible','hover','active'].map(s=>[s,cells.findIndex(
                c=>c.matches(':'+s))]))""")
            row, data = capture(page, f"play-{n}-{k:02}-{state}", state, seed, fp)
            batch.append((dict(row, **truth, positive=True, effects=effects, source="9b"), data))
        return batch


def negative(browser: Browser, opts: BrowserOptions, kind: str, k: int, used: set) -> list:
    """Independent browser controls including an actual blank document."""
    with isolated_page(browser, opts, device_scale_factor=(1, 1.25, 1.5, 2)[k % 4]) as page:
        seed = fp = None
        extra = {}
        page.emulate_media(reduced_motion="reduce")
        if kind in ("blank", "unrelated"):
            page.set_viewport_size(dict(width=1000 + k * 30, height=760))
            if kind == "unrelated":
                page.set_content(
                    "<h1>Calendar</h1><table border=1 cellpadding=17>"
                    + ("<tr>" + "<td>Lab</td>" * 7 + "</tr>") * (4 + k)
                    + "</table>"
                )
        elif kind == "loading":
            # Keep the pending screen distinct from the historical development PNGs.
            page.set_viewport_size(dict(width=1120 + 20 * k, height=790))
            page.route("**/api/puzzles", lambda route: None)
            open_app(page, opts, 4 + k, 9800000 + k)
            page.locator(".placeholder .spin").wait_for()
        elif kind == "comparison":
            seed = 9810000 + k
            page.route(
                "**/api/puzzles",
                lambda route: route.continue_(post_data=json.dumps(dict(size=6, seed=seed))),
            )
            page.goto(opts.url.rstrip("/") + "/#lab")
            page.get_by_role("button", name="Compare").press("Enter")
            page.locator(".lane .position").nth(1).wait_for()
            regions = page.locator(".position").first.evaluate(
                "b=>Array.from(b.children,c=>Number(c.dataset.region))"
            )
            fp = puzzle_fingerprint(np.array(regions).reshape(6, 6))
            assert fp not in used
            display(page, VIEWS[k % 2], bool(k % 2), 1)
        else:
            for attempt in range(100):
                seed = 9820000 + 10000 * (kind == "dialog") + 100 * k + attempt
                open_app(page, opts, 4 + k, seed)
                fp = puzzle_fingerprint(observe(page).regions)
                if fp not in used:
                    break
            assert fp not in used
            display(page, VIEWS[k + 1], bool(k % 2), 1)
            extra = labels(page)
            if kind == "dialog":
                page.locator(".help").press("Enter")
                page.locator("dialog[open]").wait_for()
        row, data = capture(page, f"{kind}-{k:02}", kind, seed, fp)
        row.setdefault("theme", "browser default")
        return [(dict(row, source="9b", **extra), data)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    opts = BrowserOptions(url=parser.parse_args().url, timeout_ms=20000)
    REPORT.mkdir(parents=True, exist_ok=True)
    output = REPORT / "dataset_summary.json"
    if output.exists() or (REPORT / "protocol.json").exists():
        raise FileExistsError("Preserve the sealed dataset")
    prior = json.loads((OLD / "development/manifest.json").read_bytes())
    # Read only canonical exclusion tokens from the historical evaluation manifest.
    used = set(
        re.findall(
            r'"fingerprint":\s*"([0-9a-f]{64})"', (OLD / "evaluation/manifest.json").read_text()
        )
    )
    assert len(used) == 26
    used.update(r["fingerprint"] for r in prior)
    used.update((ROOT / "src/puzzle_pilot/api/excluded.txt").read_text().splitlines())
    rows = [dict(r, source="9a") for r in prior if not r["positive"]]
    with launch(opts) as browser:
        summary = dict(
            format="recognition-v1",
            browser=browser.version,
            command=sys.argv,
            python=platform.python_version(),
            playwright=version("playwright"),
            opencv=cv2.__version__,
            numpy=np.__version__,
        )
        for split in ("development", "evaluation"):
            folder = DATA / split
            folder.mkdir(parents=True, exist_ok=True)
            kinds = ("cropped", "dialog", "comparison", "loading", "blank", "unrelated")
            for item in range(4, 9) if split == "development" else [*range(4, 9), *kinds]:
                slots = (
                    range(20)
                    if split == "development"
                    else (range(20, 30) if isinstance(item, int) else range(4))
                )
                for k in slots:
                    receipt = folder / f"{item}-{k:02}.json"
                    if receipt.exists():
                        batch = json.loads(receipt.read_bytes())
                    else:
                        old = {
                            r["state"]: r
                            for r in prior
                            if r["id"].startswith(f"play-{item}-{k:02}-")
                        }
                        pairs = (
                            layout(browser, opts, item, k, used, old)
                            if isinstance(item, int)
                            else negative(browser, opts, item, k, used)
                        )
                        batch = []
                        for row, data in pairs:
                            if data is not None:
                                (folder / (row["id"] + ".png")).write_bytes(data)
                            batch.append(dict(row, split=split))
                        validate(rows + batch)
                        receipt.write_text(json.dumps(batch))
                    rows.extend(batch)
                    used.update(r["fingerprint"] for r in batch)
                print(split, item, len(rows), flush=True)
            subset = [r for r in rows if r["split"] == split]
            validate(rows)
            for r in subset:
                path = (OLD if r["source"] == "9a" else DATA) / split / (r["id"] + ".png")
                assert digest(path.read_bytes()) == r["sha256"]
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps(subset))
            pos = [r for r in subset if r["positive"]]
            groups = Counter(r["fingerprint"] for r in pos)
            assert (
                len(groups) == (100 if split == "development" else 50) and min(groups.values()) >= 4
            )
            summary[split] = dict(
                sha256=digest(manifest.read_bytes()),
                images=len(subset),
                positives=len(pos),
                layouts=len(groups),
                variants=Counter(groups.values()),
                counts={
                    k: Counter(str(r[k]) for r in pos)
                    for k in ("state", "theme", "size", "viewport", "zoom", "dpr", "source")
                },
                effects={
                    k: sum(r.get("effects", {}).get(k, -1) >= 0 for r in pos)
                    for k in ("focus-visible", "hover", "active")
                },
                negatives=Counter(r["state"] for r in subset if not r["positive"]),
            )
    output.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Capture fresh Phase 9C screenshots and separate browser reference labels."""

import argparse
import json
import re

import cv2
import numpy as np

from collect_recognition import cell, display, labels, toggle
from collect_vision_dataset import (
    ROOT,
    VIEWS,
    BacktrackingSolver,
    BrowserOptions,
    capture,
    digest,
    isolated_page,
    launch,
    observe,
    open_app,
    puzzle_fingerprint,
)

REPORT = ROOT / "experiments/phase9c"
CAPTURES = REPORT / "captures"


def save(row, data):
    (CAPTURES / (row["id"] + ".png")).write_bytes(data)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5183")
    options = BrowserOptions(url=parser.parse_args().url)
    CAPTURES.mkdir(parents=True, exist_ok=True)
    used = set((ROOT / "src/puzzle_pilot/api/excluded.txt").read_text().splitlines())
    for pattern in (
        "datasets/vision/phase9*/**/manifest.json",
        "experiments/phase8c/puzzle_inventory.json",
    ):
        for manifest in ROOT.glob(pattern):
            used.update(re.findall(r'"fingerprint":\s*"([0-9a-f]{64})"', manifest.read_text()))
    rows = []
    with launch(options) as browser:
        for n in range(4, 9):
            for k in range(10):
                with isolated_page(
                    browser, options, device_scale_factor=(1, 1.25, 1.5, 2)[(k + n) % 4]
                ) as page:
                    page.emulate_media(reduced_motion="reduce")
                    for attempt in range(500):
                        seed = 9700000 + n * 100000 + k * 500 + attempt
                        open_app(page, options, n, seed)
                        initial = observe(page)
                        fingerprint = puzzle_fingerprint(initial.regions)
                        if fingerprint not in used:
                            break
                    else:
                        raise RuntimeError("No fresh canonical layout for slot")
                    used.add(fingerprint)
                    path = [
                        (a.row, a.col)
                        for a in BacktrackingSolver().solve(initial.to_board()).actions
                    ]
                    states = ["empty", "partial"]
                    if k == 0:
                        states += ["solved", "unsolvable", "dead_end"]
                    for i, state in enumerate(states):
                        if state == "partial":
                            for point in path[: n // 2]:
                                toggle(page, point)
                        if state == "solved":
                            for point in path[n // 2 :]:
                                toggle(page, point)
                            page.get_by_role("button", name="Close").press("Enter")
                        if state == "unsolvable":
                            page.get_by_test_id("reset").press("Enter")
                            board = observe(page).to_board()
                            wrong = next(
                                point for point in board.get_valid_moves() if point not in path
                            )
                            toggle(page, wrong)
                        if state == "dead_end":
                            board = observe(page).to_board()
                            while moves := board.get_valid_moves():
                                toggle(page, moves[0])
                                board.place_queen(*moves[0])
                        display(
                            page,
                            VIEWS[(n + k + i) % len(VIEWS)],
                            bool((n + k + i) % 2),
                            (0.9, 1, 1.05)[(k + i) % 3],
                        )
                        page.locator(".theme").focus()
                        if state == "partial":
                            cell(page, path[0]).focus()
                        row, data = capture(
                            page, f"play-{n}-{k:02}-{state}", state, seed, fingerprint
                        )
                        rows.append(
                            save(
                                dict(row, **labels(page), positive=state in {"empty", "partial"}),
                                data,
                            )
                        )
                        if n == 6 and k == 0 and state == "empty":
                            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                            board = row["boards"][0]["outer"]
                            left, top, right, bottom = map(round, board)
                            crop = image[top - 4 : bottom + 4, left - 4 : right + 4]
                            w, h = crop.shape[1::-1]
                            multi = np.full((h + 32, 2 * w + 56, 3), 245, np.uint8)
                            multi[16 : 16 + h, 16 : 16 + w] = crop
                            multi[16 : 16 + h, 40 + w : 40 + 2 * w] = crop
                            obscured = image.copy()
                            x, y = map(round, row["boards"][0]["centers"][0])
                            cv2.circle(obscured, (x, y), 12, (35, 35, 35), -1)
                            for name, neg in (
                                ("multiple", multi),
                                ("cropped", image[: bottom - 15]),
                                ("blank", np.full_like(image, 245)),
                                ("obscured", obscured),
                            ):
                                encoded = cv2.imencode(".png", neg)[1].tobytes()
                                rows.append(
                                    save(
                                        dict(
                                            id=name,
                                            state=name,
                                            positive=False,
                                            sha256=digest(encoded),
                                        ),
                                        encoded,
                                    )
                                )
            print(f"Captured {n}x{n}", flush=True)
        (REPORT / "capture_manifest.json").write_text(
            json.dumps(dict(browser=browser.version, rows=rows), indent=2)
        )


if __name__ == "__main__":
    main()

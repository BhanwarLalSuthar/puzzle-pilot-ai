"""Freeze and capture disjoint Phase 10D layouts through ordinary local Play."""

import argparse
import json
import platform
import re
import sys
from datetime import UTC, datetime
from importlib.metadata import version

import cv2
import numpy as np

from collect_recognition import cell, display, labels, toggle
from collect_vision_dataset import (
    STATES,
    VIEWS,
    BacktrackingSolver,
    BrowserOptions,
    capture,
    isolated_page,
    launch,
    observe,
    open_app,
    puzzle_fingerprint,
    tool,
)
from verify_browser_vision import OUT, ROOT, check_freeze, development, digest, read, save

NEGATIVES = ("cropped", "dialog", "multiple", "blur", "missing")


def excluded() -> set[str]:
    # Extract identities only from historical inventories, including consumed vision groups.
    used = set((ROOT / "src/puzzle_pilot/api/excluded.txt").read_text().splitlines())
    for path in [
        *ROOT.glob("datasets/vision/phase9*/*/manifest.json"),
        ROOT / "experiments/phase9c/capture_manifest.json",
        ROOT / "experiments/phase8c/puzzle_inventory.json",
        ROOT / "experiments/phase10c/fixtures.json",
    ]:
        used.update(re.findall(r'"(?:fingerprint|puzzle)":\s*"([0-9a-f]{64})"', path.read_text()))
    return used


def freeze():
    rows = development()
    assert all(digest(ROOT / r["path"]) == r["sha256"] for r in rows)
    assert len(rows) == 85 and read(OUT / "parity_results.json")["browser_correct"] == 75
    paths = [
        *ROOT.glob("extension/src/native/**/*.ts"),
        *ROOT.glob("extension/dist/**/*"),
        *ROOT.glob("scripts/*browser_vision.py"),
        ROOT / "scripts/collect_recognition.py",
        ROOT / "scripts/collect_vision_dataset.py",
        OUT / "parity_results.json",
    ]
    save("development_manifest.json", rows)
    protocol = dict(
        time=datetime.now(UTC).isoformat(),
        command=sys.argv,
        system=platform.platform(),
        cpu=platform.processor(),
        python=platform.python_version(),
        versions={k: version(k) for k in ["numpy", "opencv-python", "playwright", "torch"]},
        hashes={p.relative_to(ROOT).as_posix(): digest(p) for p in paths if p.is_file()},
        positive="4..8 each 10 distinct, 4 views per group. PNG. First unseen canonical ID.",
        seed="10400000 + 1000 * slot + collision offset 0..999. No random sampling.",
        variants=STATES,
        negative=NEGATIVES,
        per_negative=8,
        actors="alternating V2-D and RL-P2 by zero based capture index",
        truth="DOM oriented partition and exact queen and note flags. Reject counts as miss.",
        safe="Strict 10% inset, Euclidean pixel errors, wrong size all unsafe",
        latency="Warm worker after 4 development calls. Positive recognition times, linear P95.",
        targets=dict(exact=0.99, incorrect=0, unsafe=0, false_accept=0, median_ms=250, p95_ms=500),
        parity="Exact features mask status top3 greedy. Max logit 1e-4 probability 1e-5.",
        exclusions=len(excluded()),
    )
    with (OUT / "protocol.json").open("x") as f:
        json.dump(protocol, f, indent=2)


def stage(page, state, path):
    n = len(path)
    if state in ("notes", "near"):
        tool(page, "Mark").press("Enter")
        for point in path[n // 2 :]:
            cell(page, point).press("Enter")
        tool(page, "Queen").press("Enter")
    if state in ("partial", "near"):
        end = n // 2 if state == "partial" else n - 1
        for point in path[observe(page).count : end]:
            toggle(page, point)
    obs = observe(page)
    assert obs.count == (0, n // 2, n // 2, n - 1)[STATES.index(state)]
    assert len(obs.notes) == (n - n // 2 if state == "notes" else 0)


def transform(kind, row, data):
    if kind not in ("multiple", "blur"):
        return data
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if kind == "blur":
        image = cv2.GaussianBlur(image, (0, 0), 12)
    else:
        x, y, r, b = map(round, row["boards"][0]["outer"])
        crop = cv2.copyMakeBorder(
            image[y:b, x:r], 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(245, 245, 245)
        )
        image = np.hstack((crop, crop))
    row["dimensions"] = list(image.shape[1::-1])
    return cv2.imencode(".png", image)[1].tobytes()


def group(browser, opts, slot, n, k, kind, used):
    with isolated_page(browser, opts, device_scale_factor=(1, 1.25, 1.5, 2)[(n + k) % 4]) as page:
        page.emulate_media(reduced_motion="reduce")
        if kind == "missing":
            page.set_viewport_size(dict(width=840 + 37 * k, height=627))
            page.set_content(
                f"<h1>Schedule {k}</h1><table border=1>"
                + ("<tr>" + "<td>Meeting</td>" * 7 + "</tr>") * (4 + k)
                + "</table>"
            )
            yield capture(page, f"missing-{k}", kind)
            return
        for offset in range(1000):
            seed = 10400000 + slot * 1000 + offset
            open_app(page, opts, n, seed)
            initial = observe(page)
            fp = puzzle_fingerprint(initial.regions)
            if fp not in used:
                break
        else:
            raise RuntimeError("Canonical slot exhausted")
        path = []
        if not kind:
            path = [(a.row, a.col) for a in BacktrackingSolver().solve(initial.to_board()).actions]
            assert len(path) == n
        for i, state in enumerate((kind,) if kind else STATES):
            if not kind:
                stage(page, state, path)
            display(
                page, VIEWS[(n + k + i) % 6], bool((n + k + i) % 2), (0.9, 1, 1.05)[(k + i) % 3]
            )
            page.locator(".theme").focus()
            if state in ("notes", "partial"):
                cell(page, path[-1]).focus()
                cell(page, path[0]).hover()
            if kind == "dialog":
                page.locator(".help").press("Enter")
                page.locator("dialog[open]").wait_for()
            row, data = capture(page, f"{slot:02}-{state}", state, seed, fp)
            if not kind:
                row.update(labels(page))
            yield row, transform(kind, row, data)


def collect(url: str):
    check_freeze()
    opts = BrowserOptions(url=url, timeout_ms=30000)
    folder = OUT / "captures"
    folder.mkdir(exist_ok=True)
    used = excluded()
    assert len(used) == read(OUT / "protocol.json")["exclusions"]
    schedule = [(n, k, None) for n in range(4, 9) for k in range(10)]
    schedule.extend((4 + k % 5, k, kind) for kind in NEGATIVES for k in range(8))
    rows = []
    with launch(opts) as browser:
        for slot, (n, k, kind) in enumerate(schedule):
            receipt = folder / f"{slot:02}.json"
            if not receipt.exists():
                batch = []
                for row, data in group(browser, opts, slot, n, k, kind, used):
                    path = folder / (row["id"] + ".png")
                    with path.open("xb") as f:
                        f.write(data)
                    row.update(
                        path=path.relative_to(ROOT).as_posix(),
                        sha256=digest(path),
                        browser=browser.version,
                        slot=slot,
                    )
                    batch.append(row)
                receipt.write_text(json.dumps(batch))
            batch = read(receipt)
            fp = batch[0]["fingerprint"]
            if kind != "missing":
                assert fp and fp not in used and all(r["fingerprint"] == fp for r in batch)
                used.add(fp)
            rows.extend(batch)
            if (slot + 1) % 5 == 0:
                print(slot + 1, "groups", len(rows), "screenshots", flush=True)
    assert len(rows) == len({r["sha256"] for r in rows}) == 240
    assert sum(r["positive"] for r in rows) == 200
    save("manifest.json", rows)
    save(
        "capture.json",
        dict(
            command=sys.argv,
            manifest=digest(OUT / "manifest.json"),
            protocol=digest(OUT / "protocol.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "capture"])
    parser.add_argument("--url", default="http://127.0.0.1:5184")
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze()
    else:
        collect(args.url)

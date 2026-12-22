"""Collect fresh local Play observations for the Phase 10E offline check."""

import json
import re
import sys

from capture_browser_vision import excluded, stage, transform
from collect_recognition import display, labels
from collect_vision_dataset import (
    ROOT,
    VIEWS,
    BacktrackingSolver,
    BrowserOptions,
    capture,
    isolated_page,
    launch,
    observe,
    open_app,
    puzzle_fingerprint,
)

OUT = ROOT / "experiments/phase10e"


def collect(url: str) -> None:
    folder = OUT / "captures"
    folder.mkdir(parents=True, exist_ok=True)
    used = excluded()
    # Only canonical exclusion tokens from the previous inventory.
    used.update(
        re.findall(
            r'"fingerprint":\s*"([0-9a-f]{64})"',
            (ROOT / "experiments/phase10d/manifest.json").read_text(),
        )
    )
    options = BrowserOptions(url=url, timeout_ms=30000)
    rows = []
    with launch(options) as browser:
        for slot in range(50):
            n, k = 4 + slot // 10, slot % 10
            receipt = folder / f"{slot}.json"
            if not receipt.exists():
                with isolated_page(
                    browser, options, device_scale_factor=(1, 1.25, 1.5)[k % 3]
                ) as page:
                    page.emulate_media(reduced_motion="reduce")
                    for offset in range(1000):
                        seed = 10500000 + 1000 * slot + offset
                        open_app(page, options, n, seed)
                        initial = observe(page)
                        fp = puzzle_fingerprint(initial.regions)
                        if fp not in used:
                            break
                    else:
                        raise ValueError("Exhausted seed range")
                    path = [
                        (a.row, a.col)
                        for a in BacktrackingSolver().solve(initial.to_board()).actions
                    ]
                    assert len(path) == n
                    batch = []
                    for i, state in enumerate(("empty", "partial")):
                        stage(page, state, path)
                        display(page, VIEWS[(n + k + i) % 6], bool((n + k + i) % 2), 1)
                        page.locator(".theme").focus()
                        row, data = capture(page, f"{slot:02}-{state}", state, seed, fp)
                        row.update(**labels(page), browser=browser.version)
                        (folder / (row["id"] + ".png")).write_bytes(data)
                        batch.append(row)
                        if i and k in (0, 1):
                            kind = ("multiple", "blur")[k]
                            neg = dict(row, id=f"{slot:02}-{kind}", state=kind, positive=False)
                            data = transform(kind, neg, data)
                            neg["sha256"] = digest(data)
                            (folder / (neg["id"] + ".png")).write_bytes(data)
                            batch.append(neg)
                    receipt.write_text(json.dumps(batch))
            batch = json.loads(receipt.read_text())
            fp = batch[0]["fingerprint"]
            assert fp not in used and all(r["fingerprint"] == fp for r in batch)
            used.add(fp)
            rows.extend(batch)
            if k == 9:
                print(n, len(rows), "captures", flush=True)
    assert len(set(r["sha256"] for r in rows)) == len(rows) == 110
    assert all(digest((folder / (r["id"] + ".png")).read_bytes()) == r["sha256"] for r in rows)
    with (OUT / "manifest.json").open("x") as f:
        json.dump(dict(command=sys.argv, rows=rows), f)


def digest(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    collect(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5185")

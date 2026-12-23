"""Compare the two existing image entry points on the same development bytes."""

from statistics import median
from time import perf_counter

from playwright.sync_api import sync_playwright

from verify_browser_models import EXT, ROOT, offline, open_page
from verify_browser_search import image
from verify_browser_vision import process
from verify_native_agent import save


def main():
    evidence = dict(requests=[], errors=[], rows=[])
    with sync_playwright() as pw, offline(pw, EXT, evidence) as context:
        start = perf_counter()
        page, worker = open_page(context)
        evidence["page_worker_ms"] = 1000 * (perf_counter() - start)
        for i in range(12):
            for n in (4, 7) if i % 2 == 0 else (7, 4):
                path = ROOT / f"datasets/vision/phase9a/development/play-{n}-00-empty.png"
                data = path.read_bytes()
                for op in ("image", "solveImage") if i % 2 == 0 else ("solveImage", "image"):
                    if op == "image":
                        observation = process(page, data, "V2-D")["observation"]
                    else:
                        result = image(page, data, ["supervised-greedy"])[0]
                        observation = result["observation"]
                        observation["timing"]["decode"] = result["timing"]["decode"]
                    assert observation["status"] == "RECOGNIZED"
                    evidence["rows"].append(
                        dict(
                            op=op,
                            iteration=i,
                            file=path.name,
                            width=observation["width"],
                            height=observation["height"],
                            **observation["timing"],
                        )
                    )
        evidence["worker"] = worker.evaluate("({assetRequests,instantiations})")
    assert not evidence["errors"]
    save("timing_comparison.json", evidence)
    for op in ("image", "solveImage"):
        for width in (390, 2732):
            rows = [
                r
                for r in evidence["rows"]
                if r["iteration"] >= 2 and r["op"] == op and r["width"] == width
            ]
            print(
                op,
                width,
                {
                    k: round(median(r[k] for r in rows), 2)
                    for k in ("decode", "localization", "recognition")
                },
            )


if __name__ == "__main__":
    main()

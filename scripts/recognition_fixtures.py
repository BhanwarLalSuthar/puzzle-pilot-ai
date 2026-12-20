"""Independent OpenCV drawings and synthetic development stress tests."""

import json
from time import perf_counter

import cv2
import numpy as np

from evaluate_recognition import DATA, REPORT, pixels, recognize, write
from recognition_metrics import score, summarize


def drawing(
    n: int, stroke: int = 3, similar: bool = False, queen: bool = True, note: bool = True
) -> tuple[np.ndarray, dict]:
    """Stepped regions, solid polygon crowns and two diagonal pen strokes."""
    step = 80
    origin = 48
    end = origin + n * step
    image = np.full((end + origin, end + origin + 88, 3), 245, np.uint8)
    image[origin - 3 : end + 3, origin - 3 : end + 3] = 25
    labels = np.repeat(np.arange(n)[:, None], n, axis=1)
    labels[1::2, 0] -= 1
    queens = np.zeros_like(labels, dtype=bool)
    notes = queens.copy()
    queens[1, 2] = queen
    notes[2, 1] = note
    for r, c in np.ndindex(n, n):
        y, x = origin + r * step, origin + c * step
        k = int(labels[r, c])
        fill = (185 + k, 200, 192) if similar else (140 + 15 * k, 218 - 8 * k, 235 - 12 * k)
        image[y : y + step, x : x + step] = fill
        if c:
            cut = labels[r, c - 1] != k
            image[y : y + step, x : x + (stroke if cut else 1)] = 30 if cut else 128
        if r:
            cut = labels[r - 1, c] != k
            image[y : y + (stroke if cut else 1), x : x + step] = 30 if cut else 128
        if queens[r, c]:
            polygon = np.array(
                [[19, 25], [32, 33], [40, 18], [48, 33], [61, 25], [53, 48], [27, 48]]
            )
            cv2.fillPoly(image, [polygon + [x, y]], (24, 24, 24))
            for u, v in ((22, 25), (40, 20), (58, 25)):
                cv2.circle(image, (x + u, y + v), 4, (24, 24, 24), -1)
            cv2.rectangle(image, (x + 26, y + 51), (x + 54, y + 54), (24, 24, 24), -1)
            cv2.rectangle(image, (x + 24, y + 57), (x + 56, y + 61), (24, 24, 24), -1)
        if notes[r, c]:
            for sign in (-1, 1):
                cv2.line(
                    image,
                    (x + 40 - sign * 8, y + 32),
                    (x + 40 + sign * 8, y + 48),
                    (25, 25, 25),
                    2,
                    cv2.LINE_AA,
                )
    return image, dict(
        size=n,
        regions=labels.tolist(),
        queens=queens.tolist(),
        notes=notes.tolist(),
        state="drawing",
        id=f"drawing-{n}-{stroke}",
        fingerprint=None,
        dpr=1,
        zoom=1,
        positive=True,
        theme="synthetic",
        viewport=list(image.shape[1::-1]),
    )


def variants(image: np.ndarray, row: dict):
    yield "resize", True, cv2.resize(image, None, fx=0.76, fy=0.76, interpolation=cv2.INTER_AREA)
    encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])[1]
    yield "jpeg", True, cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    yield "brightness", True, cv2.convertScaleAbs(image, alpha=0.94, beta=12)
    yield "low_contrast", False, cv2.convertScaleAbs(image, alpha=0.15, beta=118)
    yield "blur", False, cv2.GaussianBlur(image, (0, 0), sigmaX=8)
    i = int(np.argmax(row["queens"]))
    x, y, right, bottom = row["boards"][0]["cells"][i]
    covered = image.copy()
    covered[round(y) : round(bottom), round((x + right) / 2) : round(x + 0.84 * (right - x))] = 241
    yield "occluded", False, covered
    interrupted = image.copy()
    # Cover part of a real cut, irrespective of the detector's output.
    index = next(
        r * row["size"] + c
        for r, line in enumerate(row["regions"])
        for c in range(len(line) - 1)
        if line[c] != line[c + 1]
    )
    x, y, right, bottom = row["boards"][0]["cells"][index]
    interrupted[
        round(y + 0.4 * (bottom - y)) : round(y + 0.65 * (bottom - y)),
        round(right - 0.1 * (right - x)) : round(right + 0.1 * (right - x)),
    ] = 240
    yield "interrupted", False, interrupted


def main() -> None:
    from dataclasses import asdict

    folder = REPORT / "synthetic"
    folder.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    results = []

    def run(kind, image, row):
        start = perf_counter()
        result = recognize(image)
        duration = (perf_counter() - start) * 1000
        pred = json.loads(json.dumps(asdict(result)))
        entry = score(row, pred, duration)
        entry["kind"] = kind
        results.append(entry)
        (folder / (row["id"] + ".json")).write_text(json.dumps(pred))
        cv2.imwrite(str(folder / (row["id"] + ".png")), image)

    for row in json.loads((DATA / "development/manifest.json").read_bytes()):
        if row["id"].endswith("-16-notes"):
            for kind, positive, image in variants(pixels(row), row):
                run(kind, image, dict(row, id=kind + "-" + row["id"], positive=positive))
    for n in range(4, 9):
        for stroke in (2, 4):
            image, row = drawing(n, stroke, similar=stroke == 2)
            run("drawing", image, row)
    by_kind = {
        k: summarize([r for r in results if r["kind"] == k])
        for k in sorted({r["kind"] for r in results})
    }
    write("synthetic_metrics.json", dict(by_kind=by_kind, images=results))
    for key, group in by_kind.items():
        print(key, group["statuses"], group["correct"]["n"], "correct")


if __name__ == "__main__":
    main()

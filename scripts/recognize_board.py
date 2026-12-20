"""Recognize one saved screenshot without accessing Play."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puzzle_pilot.vision.recognition import recognize  # noqa: E402


def annotate(image, result: dict):
    """Overlay predictions only. The original coordinate system is unchanged."""
    canvas = image.copy()
    geometry = result["geometry"]
    n = geometry["size"]
    if n:
        cells = geometry["cells"]
        frame = geometry["outer"]
        pitch = (frame["right"] - frame["left"]) / n
        width = max(2, round(pitch / 22))
        cv2.rectangle(
            canvas,
            (round(frame["left"]), round(frame["top"])),
            (round(frame["right"]), round(frame["bottom"])),
            (220, 235, 20),
            width,
        )
        for edge in result["boundaries"]:
            if edge["separate"] is False:
                continue
            rect = cells[edge["a"]]["rect"]
            vertical = edge["b"] - edge["a"] == 1
            start = (
                round(rect["right" if vertical else "left"]),
                round(rect["top" if vertical else "bottom"]),
            )
            end = (round(rect["right"]), round(rect["bottom"]))
            color = (50, 72, 245) if edge["separate"] is None else (255, 70, 146)
            cv2.line(canvas, start, end, color, width)
        for cell, evidence in zip(cells, result["symbols"], strict=True):
            r, c = cell["row"], cell["col"]
            region = result["regions"][r][c] if result["regions"] else "?"
            code = {"QUEEN": "Q", "NOTE": "X", "EMPTY": ".", "UNKNOWN": "?"}[evidence["symbol"]]
            color = {
                "Q": (92, 230, 255),
                "X": (158, 255, 99),
                ".": (244, 245, 245),
                "?": (92, 92, 255),
            }[code]
            x, y = map(round, cell["center"])
            font = cv2.FONT_HERSHEY_DUPLEX
            scale = pitch / 62
            text = f"{region}{code}"
            (w, h), _ = cv2.getTextSize(text, font, scale, 1)
            cv2.rectangle(
                canvas,
                (x - w // 2 - 3, y - h // 2 - 4),
                (x + w // 2 + 3, y + h // 2 + 5),
                (47, 34, 30),
                -1,
            )
            cv2.putText(canvas, text, (x - w // 2, y + h // 2), font, scale, color, 1, cv2.LINE_AA)
    banner = cv2.copyMakeBorder(canvas, 48, 0, 0, 0, cv2.BORDER_CONSTANT, value=(47, 34, 30))
    cv2.putText(
        banner,
        result["status"],
        (12, 31),
        cv2.FONT_HERSHEY_DUPLEX,
        min(0.82, image.shape[1] / 510),
        (244, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return banner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/phase9b/standalone")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error("Cannot decode image")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    result = asdict(recognize(image))
    args.output.mkdir(parents=True, exist_ok=True)
    overlay = args.output / (args.image.stem + "-recognized.png")
    output = args.output / (args.image.stem + "-recognized.json")
    if not cv2.imwrite(str(overlay), annotate(image, result)):
        raise OSError("Cannot write annotation")
    result.update(size=result["geometry"]["size"], annotated=str(overlay), json=str(output))
    for field in ("queens", "notes"):
        matrix = result[field]
        result[field + "_positions"] = (
            None
            if matrix is None
            else [[r, c] for r, row in enumerate(matrix) for c, v in enumerate(row) if v]
        )
    output.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "reason",
                    "size",
                    "regions",
                    "queens_positions",
                    "notes_positions",
                    "timings_ms",
                    "annotated",
                    "json",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

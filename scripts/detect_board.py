"""Write JSON and a geometry overlay for one local screenshot."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from puzzle_pilot.vision import detect  # noqa: E402


def annotate(
    image: np.ndarray, prediction: dict, truth: tuple | list = (), label: str = ""
) -> np.ndarray:
    """Draw predictions and optional independent reference boxes after inference."""
    out = image.copy()
    teal = (225, 245, 0)
    pink = (160, 20, 255)
    yellow = (0, 232, 255)
    thickness = max(1, round(min(image.shape[:2]) / 600))

    def box(bounds, color, width):
        x, y, r, b = map(round, bounds)
        cv2.rectangle(out, (x, y), (r - 1, b - 1), color, width)

    for board in truth:
        box(board["outer"], pink, 3 * thickness)
        for rect, center in zip(board["cells"], board["centers"], strict=True):
            box(rect, pink, 1)
            cv2.circle(out, tuple(map(round, center)), 5 * thickness, pink, thickness)
    if prediction["outer"]:
        box(prediction["outer"].values(), yellow, thickness)
        for cell in prediction["cells"]:
            box(cell["rect"].values(), teal, thickness)
            cv2.circle(out, tuple(map(round, cell["center"])), 3 * thickness, yellow, -1)
    size = prediction["size"]
    title = f"{size}x{size}" if size else prediction["status"]
    text = f"{title}  {prediction['score']:.3f}  {label}"
    scale = min(0.7 * thickness, out.shape[1] / max(1, len(text) * 22))
    band = round(48 * scale)
    out = cv2.copyMakeBorder(out, band, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 25, 22))
    cv2.putText(
        out,
        text,
        (6, round(0.72 * band)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/phase9a/standalone"))
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error("Could not decode the screenshot")
    result = asdict(detect(image))
    args.output.mkdir(exist_ok=True, parents=True)
    base = args.output / (args.image.stem + "-geometry")
    png = Path(str(base) + ".png")
    if png.resolve() == args.image.resolve():
        parser.error("Choose another output directory")
    if not cv2.imwrite(str(png), annotate(image, result)):
        raise OSError(png)
    Path(str(base) + ".json").write_text(json.dumps(result, indent=2))
    print(result["status"], result["size"], result["reason"], base)


if __name__ == "__main__":
    main()

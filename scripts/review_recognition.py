"""Build a local side-by-side gallery entirely from saved predictions."""

import html
import json
import os
from pathlib import Path

import cv2

from evaluate_recognition import DATA, REPORT, image_path, pixels, sha
from recognize_board import annotate

FOLDER = REPORT / "annotated_examples"
STYLE = """
body{margin:auto;max-width:1220px;padding:3vw;background:#121622;color:#eff2fa;
font:16px/1.5 system-ui} h1{letter-spacing:-.035em} p{max-width:78ch;color:#bfc9dd}
article{background:#1d2436;margin:24px 0;padding:18px;border-radius:14px}
header{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
b{color:#81e9d8}section{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
a{color:#a6c4ff;text-decoration:none}img{display:block;width:100%;height:clamp(200px,42vw,510px);
object-fit:contain;background:#131825;margin:8px 0;border-radius:6px}
small{color:#ffd39d}@media(max-width:650px){section{grid-template-columns:1fr}}
"""


def panel(source: Path, image, pred: dict, row: dict, split: str) -> str:
    target = FOLDER / f"{split}-{row['id']}.png"
    if not cv2.imwrite(str(target), annotate(image, pred)):
        raise OSError("Could not save annotation")

    def link(label, path):
        url = Path(os.path.relpath(path, REPORT)).as_posix()
        return f'<a href="{url}">{label}<img loading="lazy" src="{url}" alt="{label}"></a>'

    return f"""<article><header><strong>{split} / {row["id"]}</strong>
    <b>{row["outcome"]} · {pred["status"]}</b></header>
    <p>{row["theme"]} · {row["viewport"]} · {row["dpr"]}× · {row["ms"]:.1f} ms</p>
    <small>{html.escape(pred["reason"])}</small>
    <section>{link("Source", source)}{link("Prediction", target)}</section></article>"""


def select(rows: list[dict]) -> set[str]:
    selected = {r["id"] for r in rows if r["outcome"] in ("incorrect", "false_accept", "rejected")}
    for n in range(4, 9):
        group = [r for r in rows if r["size"] == n and r["positive"]]
        for state in ("notes", "dead_end" if n % 2 else "near"):
            selected.add(next(r["id"] for r in group if r["state"] == state))
    for key in ("theme", "viewport", "state"):
        for value in sorted({str(r[key]) for r in rows}):
            selected.add(next(r["id"] for r in rows if str(r[key]) == value))
    return selected


def main() -> None:
    FOLDER.mkdir(exist_ok=True)
    sections = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Phase 9B · Visual review</title><style>{STYLE}</style>
    <h1>Regional Queens · Visual review</h1>
    <p>Phase 9B / Recorded pixel predictions. Open either image at full resolution.
    Cyan outlines the frame. Violet shows a divider and red marks an uncertain edge.
    Each badge pairs the inferred region ID with Q for queen, X for note,
    a dot for empty or ? for unresolved evidence. Rejections are unusable.</p>"""
    ]
    for split in ("evaluation", "development"):
        metrics = json.loads((REPORT / f"{split}_metrics.json").read_bytes())["pixels"]
        scores = json.loads((REPORT / f"{split}_scores.json").read_bytes())
        rows = {r["id"]: r for r in scores if r["mode"] == "pixels"}
        manifest = {r["id"]: r for r in json.loads((DATA / split / "manifest.json").read_bytes())}
        selected = (
            select(list(rows.values()))
            if split == "evaluation"
            else {
                r["id"]
                for r in rows.values()
                if r["outcome"] in ("incorrect", "false_accept", "rejected")
                or r["id"] in ("play-4-00-notes", "play-8-19-dead_end")
            }
        )
        log = REPORT / f"{split}_pixels.jsonl"
        if sha(log.read_bytes()) != metrics["prediction_sha256"]:
            raise ValueError("Prediction digest mismatch")
        sections.append(f"<h2>{split.title()} · {len(selected)} captures</h2>")
        with log.open() as stream:
            for line in stream:
                record = json.loads(line)
                key = record["id"]
                if key in selected:
                    row = manifest[key]
                    sections.append(
                        panel(image_path(row), pixels(row), record["result"], rows[key], split)
                    )
    sections.append("<h2>Synthetic stress tests</h2><p>Separate from browser scores.</p>")
    seen = set()
    for row in json.loads((REPORT / "synthetic_metrics.json").read_bytes())["images"]:
        if row["kind"] in seen and row["outcome"] not in ("incorrect", "false_accept", "rejected"):
            continue
        seen.add(row["kind"])
        path = REPORT / "synthetic" / (row["id"] + ".png")
        pred = json.loads(path.with_suffix(".json").read_bytes())
        sections.append(panel(path, cv2.imread(str(path)), pred, row, "synthetic"))
    (REPORT / "visual_review.html").write_text("\n".join(sections) + "</html>", encoding="utf8")
    print(len(list(FOLDER.glob("*.png"))), "overlays")


if __name__ == "__main__":
    main()

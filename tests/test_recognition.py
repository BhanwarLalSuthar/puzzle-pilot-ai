"""Small drawings exercise the production boundary with no saved corpora."""

import ast
import inspect
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from puzzle_pilot.vision.recognition import Outcome, recognize  # noqa: E402
from puzzle_pilot.vision.recognition.regions import partition  # noqa: E402


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("n", range(4, 9))
@pytest.mark.parametrize("similar", [True, False])
def test_oriented_board_and_symbols(n, similar):
    from recognition_fixtures import drawing

    image, truth = drawing(n, 2 if similar else 4, similar)
    res = recognize(image)
    assert res.status == Outcome.RECOGNIZED
    board = res.to_board()
    assert board.size == n and np.array_equal(board.regions, truth["regions"])
    assert np.array_equal(board.queens, truth["queens"])
    assert np.array_equal(res.notes, truth["notes"])
    assert board.queen_count == 1 and res.notes[2][1] and not board.queens[2, 1]
    board.reset()
    assert res.to_board().queen_count == 1
    assert len(res.boundaries) == 2 * n * (n - 1)
    for edge in res.boundaries:
        assert edge.separate == (board.regions.flat[edge.a] != board.regions.flat[edge.b])
        assert edge.dark_fraction == int(edge.separate)
    assert res.geometry.cells[n + 2].center == (248, 168)
    second = recognize(image.copy())
    assert replace(res, timings_ms={}) == replace(second, timings_ms={})


def test_empty_uncertainty_and_conflicts():
    from recognition_fixtures import drawing

    empty, _ = drawing(5, queen=False, note=False)
    res = recognize(empty)
    assert res.to_board().queen_count == 0
    assert all(s.symbol == "EMPTY" for s in res.symbols)
    unknown = empty.copy()
    cv2.circle(unknown, (88, 88), 9, (24, 24, 24), -1)
    rejected = recognize(unknown)
    assert rejected.status == Outcome.SYMBOL_UNCERTAIN
    assert rejected.uncertain_cells == ((0, 0),) and rejected.queens is None
    with pytest.raises(ValueError):
        rejected.to_board()
    ambiguous = empty.copy()
    ambiguous[70:88, 126:130] = 22
    assert (0, 1) in recognize(ambiguous).uncertain_boundaries
    two, _ = drawing(5)
    two[136:200, 296:360] = two[136:200, 216:280]
    assert recognize(two).status == Outcome.INVALID_QUEEN_STATE


def test_connected_components_and_count():
    from recognition_fixtures import drawing

    image, _ = drawing(5)
    res = recognize(image)
    edges = list(res.boundaries)
    # One spurious join leaves a parallel cut inside the merged component.
    index = next(i for i, e in enumerate(edges) if e.separate)
    edges[index] = replace(edges[index], separate=False)
    with pytest.raises(ValueError, match="connected component"):
        partition(5, tuple(edges))
    # Isolate the top right cell by closing its left edge.
    image[48:128, 367:370] = 23
    assert recognize(image).status == Outcome.INVALID_REGION_STRUCTURE


def test_negatives_and_no_label_argument():
    from recognition_fixtures import drawing

    image, _ = drawing(5)
    for pixels in (image[:240], np.zeros_like(image), np.hstack([image, image])):
        assert recognize(pixels).status != Outcome.RECOGNIZED
    assert list(inspect.signature(recognize).parameters) == ["pixels", "config"]
    with pytest.raises(TypeError):
        recognize(image, regions=[[1]])
    with pytest.raises(TypeError):
        recognize("play.png")
    with pytest.raises(TypeError):
        recognize(image, recognize(image).geometry)
    for path in Path(inspect.getfile(recognize)).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.module in {
                    "puzzle_pilot.environment",
                    "localization",
                    "geometry",
                    "time",
                    "dataclasses",
                    "enum",
                    "symbols",
                    "regions",
                }
            if isinstance(node, ast.Import):
                assert all(a.name in {"numpy", "cv2"} for a in node.names)


def test_scoring_and_split_isolation():
    from collect_vision_dataset import validate
    from recognition_fixtures import drawing
    from recognition_metrics import normalized, score, summarize

    image, truth = drawing(5)
    row = dict(truth, split="development", fingerprint="canonical", sha256="one")
    validate([row, dict(row, sha256="two")])
    with pytest.raises(ValueError, match="Canonical"):
        validate([row, dict(row, sha256="two", split="evaluation")])
    pred = json.loads(json.dumps(asdict(recognize(image))))
    pred["regions"] = [[100 - 3 * x for x in line] for line in pred["regions"]]
    assert normalized(pred["regions"]) == normalized(row["regions"])
    good = score(row, pred, 5)
    assert good["complete"]
    pred["regions"].reverse()
    bad = score(row, pred, 5)
    assert bad["outcome"] == "incorrect" and not bad["regions"]
    rejected = score(row, dict(pred, status="REGION_UNCERTAIN"), 10)
    summary = summarize([good, bad, rejected])
    assert summary["conditional"]["exact"]["complete"]["rate"] == 0.5
    assert summary["unconditional"]["exact"]["complete"]["rate"] == 1 / 3
    assert summary["unconditional"]["confusion"]["QUEEN"]["MISSING"] == 1

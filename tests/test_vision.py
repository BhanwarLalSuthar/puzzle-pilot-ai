"""Pixel-only localization contracts, synthetic grids and local Chrome regressions."""

import ast
import inspect
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from puzzle_pilot.vision import Rect, Scale, Settings, Status, detect, subdivide  # noqa: E402


def grid(n: int = 6, side: int = 319, dark: bool = False) -> np.ndarray:
    image = np.full((side + 96, side + 173), 36 if dark else 245, np.uint8)
    x, y = 115, 34
    image[y : y + side, x : x + side] = 18
    image[y + 3 : y + side - 3, x + 3 : x + side - 3] = 184
    for i in range(1, n):
        k = round(3 + (side - 6) * i / n)
        image[y + k : y + k + 1, x + 3 : x + side - 3] = 132
        image[y : y + side, x + k - 1 : x + k + 2] = 22
    return image


@pytest.mark.parametrize(
    "args", [(1, 1, 1, 5), (0, 0, 2, 0), (-1, 2, 4, 5), (1, 2, float("nan"), 4)]
)
def test_bad_rect(args):
    with pytest.raises(ValueError):
        Rect(*args)


def test_fractional_grid_and_scale():
    rect = Rect(0.1, 0.7, 369.2, 369.8)
    cells = subdivide(rect, 7)
    for i, c in enumerate(cells):
        assert (c.row, c.col) == divmod(i, 7)
        assert c.rect.center == c.center
        if c.col:
            assert c.rect.left == cells[i - 1].rect.right
    assert cells[24].center == pytest.approx(rect.center)
    scale = Scale.from_dimensions((488, 1055), (390, 844))
    assert scale.pixels((195, 422)) == (244, 527.5)
    assert scale.css(scale.pixels(cells[33].center)) == pytest.approx(cells[33].center)
    with pytest.raises(ValueError):
        Scale.from_dimensions((4, 0), (2, 2))
    with pytest.raises(ValueError):
        subdivide(rect, 9)


@pytest.mark.parametrize("n", range(4, 9))
@pytest.mark.parametrize(("dark", "side"), [(False, 317), (True, 598)])
def test_pitch_and_position(n, dark, side):
    pixels = grid(n, side, dark)
    result = detect(pixels)
    assert result.status == Status.DETECTED
    assert result.size == n and len(result.cells) == n * n
    assert result.outer == Rect(115, 34, 115 + side, 34 + side)
    assert detect(cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)) == result


@pytest.mark.parametrize(
    "pixels",
    [
        np.empty((0, 0), np.uint8),
        np.zeros((500, 600), np.uint8),
        grid()[:-100],
        grid()[:, 164:],
        grid()[:, ::2],
    ],
)
def test_rejection_has_no_coordinates(pixels):
    result = detect(pixels)
    assert result.status != Status.DETECTED and result.reason
    assert result.size is result.outer is None and not result.cells


def test_ambiguity_and_broken_lines():
    assert detect(np.hstack([grid(4), grid(8)])).status == Status.MULTIPLE_CANDIDATES
    assert detect(grid(), Settings(min_gap=1)).status == Status.GRID_SIZE_UNCERTAIN
    image = grid()
    image[90:320, 147:400] = 241
    assert detect(image).status == Status.GRID_SIZE_UNCERTAIN


def test_inference_boundary():
    assert list(inspect.signature(detect).parameters) == ["pixels", "settings"]
    with pytest.raises(TypeError):
        detect("play-4-00-empty.png")
    with pytest.raises(TypeError):
        detect(grid(), size=6)
    root = Path(inspect.getfile(detect)).parent
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.module in {
                    "dataclasses",
                    "enum",
                    "math",
                    "numpy.typing",
                    "geometry",
                    "localization",
                }
            if isinstance(node, ast.Import):
                assert all(alias.name in {"numpy", "cv2"} for alias in node.names)


def test_grouping_and_scoring(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from collect_vision_dataset import validate
    from evaluate_board_detection import score, summarize

    row = dict(
        id="sample",
        split="development",
        fingerprint="layout",
        sha256="1",
        positive=True,
        size=6,
        dpr=1,
        theme="light",
        state="empty",
        viewport=[492, 415],
        zoom=1,
    )
    validate([row, dict(row, sha256="2")])
    with pytest.raises(ValueError, match="Canonical"):
        validate([row, dict(row, sha256="2", split="evaluation")])
    with pytest.raises(ValueError, match="Repeated"):
        validate([row, row])
    result = asdict(detect(grid()))
    row["boards"] = [
        dict(
            outer=[115, 34, 434, 353],
            cells=[list(c["rect"].values()) for c in result["cells"]],
            centers=[c["center"] for c in result["cells"]],
        )
    ]
    good = score(row, result, 10)
    assert good["outcome"] == "correct" and good["safe"] == 36
    assert score(dict(row, positive=False), result, 10)["outcome"] == "false_accept"
    result["cells"][0]["center"] = (119, 38)
    bad = score(row, result, 10)
    assert bad["outcome"] == "incorrect" and bad["inside"] == 36 and bad["safe"] == 35
    result["cells"][0]["center"] = (0, 0)
    outside = score(row, result, 10)
    assert outside["inside"] == 35
    assert summarize([good, bad, outside]) == summarize([outside, bad, good])


@pytest.mark.browser
def test_real_play_pixels(request):
    if not request.config.getoption("--live-browser"):
        pytest.skip("Start the app and pass --live-browser")
    from puzzle_pilot.automation.browser import BrowserOptions, isolated_page, launch, open_app

    options = BrowserOptions(
        url=request.config.getoption("--browser-url"),
        channel=request.config.getoption("--browser-channel"),
    )
    with launch(options) as browser:
        for n in range(4, 9):
            with isolated_page(browser, options, device_scale_factor=1.25) as page:
                if n % 2:
                    page.set_viewport_size(dict(width=390, height=844))
                open_app(page, options, n, 9580012)
                board = page.get_by_test_id("puzzle-board")
                board.wait_for()
                if n % 2:
                    page.locator(".theme").click()
                page.evaluate("document.fonts.ready")
                raw = page.screenshot(animations="disabled")
                result = detect(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
                assert result.size == n
                rect = board.bounding_box()
                assert result.outer.center == pytest.approx(
                    (
                        (rect["x"] + rect["width"] / 2) * 1.25,
                        (rect["y"] + rect["height"] / 2) * 1.25,
                    ),
                    abs=2,
                )

"""Screenshot entry points, replay, resource bounds and frozen actor behavior."""

import json
import subprocess
import sys
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from fastapi.testclient import TestClient  # noqa: E402

from puzzle_pilot.api.app import app  # noqa: E402
from puzzle_pilot.data.integrity import sha256_file  # noqa: E402
from puzzle_pilot.evaluation.held_out_run import model_fingerprint  # noqa: E402
from puzzle_pilot.search import Limits, SearchResult, Stats, Status  # noqa: E402
from puzzle_pilot.search.actors import ROOT  # noqa: E402
from puzzle_pilot.search.policy import EXPORTS  # noqa: E402
from puzzle_pilot.vision.recognition import recognize  # noqa: E402
from puzzle_pilot.vision.solution import (  # noqa: E402
    ScreenshotSolver,
    SolveOptions,
    coordinates,
    solve_image,
    verify_solution,
)
from puzzle_pilot.vision.solution.annotation import Overlay  # noqa: E402
from puzzle_pilot.vision.solution.image_io import (  # noqa: E402
    MAX_BYTES,
    MAX_SIDE,
    PNG,
    ImageInputError,
    decode_image,
)

ROUTE = "/api/v1/vision/solve"
HEADER = {"content-type": "image/png"}


def encode(image, suffix=".png"):
    return cv2.imencode(suffix, image)[1].tobytes()


@pytest.fixture
def board_image(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from recognition_fixtures import drawing

    return drawing(5, stroke=4)


def test_decode_solve_preserve_map_and_annotate(board_image):
    source, truth = board_image
    original = source.copy()
    data = encode(source)
    for suffix in (".png", ".jpg"):
        assert decode_image(encode(source, suffix)).shape == source.shape
    result = solve_image(data, options=SolveOptions(overlay=Overlay.SOLUTION))
    assert result.verification_status == "VERIFIED"
    assert result.regions == tuple(map(tuple, truth["regions"]))
    assert result.existing_queens == coordinates(truth["queens"]) == ((1, 2),)
    assert result.notes == ((2, 1),)
    assert len(result.placements) == 4 and (1, 2) in result.final_queens
    for order, placement in enumerate(result.placements, 1):
        assert placement.order == order
        cell = result.cells[placement.action]
        assert (placement.row, placement.col, placement.center) == (
            cell.row,
            cell.col,
            cell.rect.center,
        )
    assert decode_image(result.annotation_png).shape == source.shape
    assert np.array_equal(source, original)
    assert np.array_equal(decode_image(data), original)
    assert "annotation_png" not in result.to_dict()


def test_replay_and_uncertainty(board_image):
    image, _ = board_image
    obs = recognize(image)
    for actions in ((7,), (), (-1,), (30,)):
        with pytest.raises(ValueError):
            verify_solution(obs, actions)
    pixels = image.copy()
    cv2.circle(pixels, (88, 88), 9, (24, 24, 24), -1)
    data = encode(pixels)
    result = solve_image(data, options=SolveOptions(overlay=Overlay.SOLUTION))
    assert result.recognition_status == "SYMBOL_UNCERTAIN"
    assert result.uncertain_cells == ((0, 0),)
    assert not result.placements and not result.final_queens and result.annotation_png is None
    debug = solve_image(data, options=SolveOptions(overlay=Overlay.RECOGNITION))
    assert decode_image(debug.annotation_png).shape == image.shape


def test_solver_failure_classification(board_image, monkeypatch):
    from puzzle_pilot.vision import solution

    image, _ = board_image
    data = encode(image)
    profile = solution.classical_config(solution.PROFILE)
    monkeypatch.setattr(
        solution, "classical_config", lambda _: replace(profile, limits=Limits(expanded=0))
    )
    budget = solve_image(data)
    assert (budget.solver_status, budget.statistics["budget"]) == ("BUDGET_EXHAUSTED", "expanded")
    monkeypatch.setattr(solution, "classical_config", lambda _: profile)
    for status, actions, expected in (
        (Status.RESTRICTED_SEARCH_EXHAUSTED, (), Status.RESTRICTED_SEARCH_EXHAUSTED),
        (Status.SOLVED, (7,), "VERIFICATION_FAILED"),
    ):
        simulated = SearchResult(profile, None, 5, status, actions, Stats(), None, ())
        with monkeypatch.context() as stub:
            stub.setattr(solution, "search", Mock(return_value=simulated))
            result = solve_image(data)
            assert expected in (result.solver_status, result.overall_status)
            assert not result.placements and result.failure_reason

    def unavailable(*_):
        raise FileNotFoundError

    solver = ScreenshotSolver()
    monkeypatch.setattr(solver, "select", unavailable)
    rejected = solver.solve_image(data, "supervised-greedy")
    assert rejected.solver_status == "MODEL_UNAVAILABLE"
    assert not rejected.placements and "V2-D" in rejected.failure_reason


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b"", "MISSING_IMAGE"),
        (b"GIF89a", "UNSUPPORTED_FORMAT"),
        (PNG + b"x" * 30, "MALFORMED_IMAGE"),
        (
            PNG + b"\0\0\0\rIHDR" + (MAX_SIDE + 1).to_bytes(4, "big") + b"\0\0\0\1" + bytes(9),
            "DIMENSIONS_TOO_LARGE",
        ),
        (b"\xff\xd8\xff", "MALFORMED_IMAGE"),
        (b"x" * (MAX_BYTES + 1), "UPLOAD_TOO_LARGE"),
    ],
)
def test_bad_images(raw, code):
    with pytest.raises(ImageInputError) as exc:
        decode_image(raw)
    assert exc.value.code == code


@pytest.mark.parametrize(
    "options",
    [
        SolveOptions(sampling_seed=1),
        SolveOptions(temperature=float("nan")),
        SolveOptions(device="bogus"),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        solve_image(b"", options=options)


def test_upload_contract(board_image):
    data = encode(board_image[0])
    with TestClient(app) as client:
        caps = client.get("/api/v1/vision/capabilities").json()
        assert caps["board_sizes"] == list(range(4, 9))
        success = client.post(ROUTE, content=data, headers=HEADER)
        payload = success.json()
        assert success.status_code == 200 and payload["api_version"] == "v1"
        assert payload["verification_status"] == "VERIFIED" and "annotation" not in payload
        assert success.headers["cache-control"] == "no-store"
        optional = client.post(ROUTE + "?overlay=solution", content=data, headers=HEADER)
        assert optional.json()["annotation"]["media_type"] == "image/png"
        for query in (
            "?temperature=nan",
            "?solver=unknown",
            "?image=https://example.invalid",
            "?device=cpu&device=cpu",
        ):
            assert client.post(ROUTE + query, content=data, headers=HEADER).status_code == 422
        assert (
            client.post(ROUTE, content=iter([bytes(MAX_BYTES), b"x"]), headers=HEADER).status_code
            == 413
        )
        assert (
            client.post(ROUTE, content=data, headers={"content-type": "image/jpeg"}).status_code
            == 415
        )


def test_cli_spaces_and_exit_codes(board_image, tmp_path):
    script = ROOT / "scripts/solve_screenshot.py"
    image = tmp_path / "board image.png"
    output = tmp_path / "result file.json"
    image.write_bytes(encode(board_image[0]))
    command = [sys.executable, str(script), "--image", str(image), "--json", str(output)]
    success = subprocess.run(command, capture_output=True, text=True)
    assert success.returncode == 0 and "Placements" in success.stdout
    assert json.loads(output.read_bytes())["verification_status"] == "VERIFIED"
    image.write_bytes(encode(np.full_like(board_image[0], 245)))
    assert subprocess.run(command, capture_output=True).returncode == 3
    image.write_bytes(b"invalid")
    assert subprocess.run(command, capture_output=True).returncode == 2


def test_seeded_sampling_does_not_change_weights(board_image):
    folder, _ = EXPORTS["RL-P2"]
    directory = ROOT / "artifacts" / folder
    if not directory.is_dir():
        pytest.skip("Install the optional RL-P2 inference export")
    files = {f: sha256_file(f) for f in directory.iterdir() if f.is_file()}
    solver = ScreenshotSolver()
    actor = solver.select("rl-sampled", "cpu", 81, 0.8).actor
    before = model_fingerprint(actor.model)
    data = encode(board_image[0])
    opts = SolveOptions(sampling_seed=81, temperature=0.8)
    first, second = [solver.solve_image(data, "rl-sampled", opts) for _ in range(2)]
    assert (first.placements, first.solver_status, first.statistics) == (
        second.placements,
        second.solver_status,
        second.statistics,
    )
    assert first.statistics["evaluations"] > 0
    assert first.model.name == "RL-P2" and first.sampling_seed == 81
    assert model_fingerprint(actor.model) == before
    assert {f: sha256_file(f) for f in files} == files


def test_extension_origin_and_observation(board_image, monkeypatch):
    from puzzle_pilot.api.app import EXTENSION
    from puzzle_pilot.vision import solution

    monkeypatch.setattr(solution, "search", Mock(side_effect=AssertionError))
    headers = {**HEADER, "origin": EXTENSION}
    data = encode(board_image[0])
    with TestClient(app) as client:
        assert client.get("/api/health", headers=headers).status_code == 403
        assert client.get("/api/v1/vision/capabilities", headers=headers).json()["operations"] == [
            "observe",
            "step",
            "solve",
        ]
        path = "/api/v1/vision/observe"
        other = {**headers, "origin": EXTENSION + "x"}
        assert client.post(path, content=data, headers=other).status_code == 403
        obs = client.post(path, content=data, headers=headers).json()
        assert obs["overall_status"] == "OBSERVED"
        assert obs["existing_queens"] == [[1, 2]] and obs["notes"] == [[2, 1]]
        assert obs["solver_status"] == "NOT_RUN" and obs["placements"] == []
        for url in (
            path + "?solver=classical",
            "/api/v1/vision/step",
            "/api/v1/vision/step?solver=rl-hybrid",
        ):
            assert client.post(url, content=data, headers=headers).status_code == 422


@pytest.mark.parametrize("mode", ["supervised-greedy", "rl-greedy", "rl-sampled"])
def test_step_never_searches_or_plans(board_image, monkeypatch, mode):
    from puzzle_pilot.vision import solution

    folder, _ = EXPORTS["V2-D" if mode.startswith("supervised") else "RL-P2"]
    if not (ROOT / "artifacts" / folder).is_dir():
        pytest.skip("Requires the corresponding frozen actor")
    monkeypatch.setattr(solution, "search", Mock(side_effect=AssertionError))
    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/vision/step?solver={mode}", content=encode(board_image[0]), headers=HEADER
        )
        result = response.json()
        assert result["overall_status"] == "ACTION_SELECTED" and not result["final_queens"]
        assert result["statistics"]["forward_calls"] == len(result["placements"]) == 1
        assert 0 <= result["statistics"]["probability"] <= 1
        action = result["placements"][0]["action"]
        assert recognize(board_image[0]).to_board().get_action_mask()[action]

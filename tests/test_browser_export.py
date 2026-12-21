"""Optional dynamic export tests using only the pinned portable actors."""

import json
from pathlib import Path

import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("name", ["V2-D", "RL-P2"])
def test_browser_actor(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_browser_models import EXPORTS, ROOT, export_actor

    source = ROOT / "artifacts" / EXPORTS[name][0]
    if not (source / "model.pt").exists():
        pytest.skip("Portable actor absent")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        metadata = export_actor(name, tmp_path)
    finally:
        torch.set_num_threads(threads)
    assert metadata["input"] == ["B", 10, "N", "N"]
    assert metadata["output"] == ["B", "N**2"]
    assert metadata["operators"]["Conv"] == 10
    assert metadata["operators"]["InstanceNormalization"] == 9
    assert metadata["source"] == metadata["after"]
    assert (
        metadata["source"]["tensor_sha256"]
        == json.loads((source / "model_config.json").read_bytes())["tensor_sha256"]
    )
    assert metadata["source"]["parameters"] == 301889
    assert metadata["checked_sizes"] == list(range(4, 9))


def test_validation_geometry(corrected_board, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from browser_fixtures import regions_from_edges
    from puzzle_pilot.data.encoding import encode_state

    corrected_board.place_queen(0, 1)
    assert (regions_from_edges(encode_state(corrected_board)) == corrected_board.regions).all()

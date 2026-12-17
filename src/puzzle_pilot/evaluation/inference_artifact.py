"""Portable policy weights, observable inference and warmed resource measurements."""

from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import torch

from puzzle_pilot.data.encoding import FEATURE_SCHEMA_VERSION, FeatureChannel, encode_state
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import GameStatus, PuzzleBoard, decode_action
from puzzle_pilot.models import (
    PolicyConfig,
    PuzzlePolicyNetwork,
    greedy_action,
    masked_probabilities,
)
from puzzle_pilot.training.run_files import atomic_text, write_json

from .held_out import public_puzzles
from .held_out_run import model_fingerprint
from .replay import synchronize
from .supervised_final import DATASET, load_final_model

ARTIFACT = Path("artifacts/puzzlepilot_v2_d")
FORMAT = "puzzle-pilot-inference-v1"
SCHEMA = {
    "version": FEATURE_SCHEMA_VERSION,
    "dtype": "float32",
    "shape": ["channels", "size", "size"],
    "channels": [c.name.lower() for c in FeatureChannel],
    "action_order": "zero-based row-major",
}
FILES = ("model.pt", "model_config.json", "feature_schema.json", "model_card.md")


def export_artifact(directory: Path, model: PuzzlePolicyNetwork, identity: dict, card: str) -> None:
    """Publish a complete inference-only artifact, preserving an existing export."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        previous = load_artifact(directory)
        if (
            model_fingerprint(previous) != model_fingerprint(model)
            or read_json(directory / "model_config.json")["source_checkpoint_sha256"]
            != identity["sha256"]
        ):
            raise ValueError("Existing export has a different model identity")
        return
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp) / directory.name
        staging.mkdir()
        payload = {
            "format": FORMAT,
            "model_config": asdict(model.config),
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        }
        torch.save(payload, staging / "model.pt")
        model_sha = sha256_file(staging / "model.pt")
        write_json(
            staging / "model_config.json",
            {
                "format": FORMAT,
                "model": payload["model_config"],
                "tensor_sha256": model_fingerprint(model),
                "source_checkpoint_sha256": identity["sha256"],
            },
        )
        write_json(staging / "feature_schema.json", SCHEMA)
        atomic_text(staging / "model_card.md", card.replace("{model_sha256}", model_sha))
        write_json(
            staging / "checksums.json", {name: sha256_file(staging / name) for name in FILES}
        )
        staging.rename(directory)


def load_artifact(directory: Path, device: str = "cpu") -> PuzzlePolicyNetwork:
    """Verify packaging and deserialize exclusively with tensor-safe PyTorch loading."""
    hashes = read_json(directory / "checksums.json")
    if set(hashes) != set(FILES) or any(
        sha256_file(directory / f) != digest for f, digest in hashes.items()
    ):
        raise ValueError("Inference artifact checksum or manifest differs")
    config = read_json(directory / "model_config.json")
    payload = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if (
        set(payload) != {"format", "model_config", "feature_schema_version", "model"}
        or payload["format"] != config["format"]
        or config["format"] != FORMAT
        or payload["feature_schema_version"] != FEATURE_SCHEMA_VERSION
        or read_json(directory / "feature_schema.json") != SCHEMA
        or payload["model_config"] != config["model"]
    ):
        raise ValueError("Unsupported inference artifact format or feature schema")
    model = PuzzlePolicyNetwork(PolicyConfig(**config["model"]))
    model.load_state_dict(payload["model"], strict=True)
    if model_fingerprint(model) != config["tensor_sha256"]:
        raise ValueError("Restored inference tensor fingerprint differs")
    return model.to(device).eval().requires_grad_(False)


def board_inputs(boards: list[PuzzleBoard], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode homogeneous observable boards and move only the active batch."""
    features = torch.from_numpy(np.stack([encode_state(board) for board in boards])).to(device)
    mask = features[:, FeatureChannel.LEGAL_PLACEMENTS].bool().flatten(1)
    return features, mask


@torch.inference_mode()
def ranked_actions(model: PuzzlePolicyNetwork, board: PuzzleBoard) -> list[dict]:
    """Return ranked legal actions and masked probabilities for one board."""
    if board.status is not GameStatus.IN_PROGRESS:
        return []
    device = str(next(model.parameters()).device)
    features, legal = board_inputs([board], device)
    logits = model(features)
    probs = masked_probabilities(logits, legal)[0].tolist()
    scores = logits[0].tolist()
    indices = sorted(
        np.flatnonzero(board.get_action_mask()).tolist(), key=lambda i: (-scores[i], i)
    )
    return [
        {"action": i, "row": i // board.size, "column": i % board.size, "probability": probs[i]}
        for i in indices
    ]


def greedy_inference(model: PuzzlePolicyNetwork, board: PuzzleBoard) -> dict:
    """Continue from the supplied observable board until solved or dead end."""
    current = board.copy()
    moves = []
    initial_ranking = ranked_actions(model, current)
    ranking = initial_ranking
    while ranking:
        action = ranking[0]["action"]
        current.place_queen(*decode_action(action, current.size))
        moves.append(action)
        ranking = ranked_actions(model, current)
    return {"ranked_actions": initial_ranking, "moves": moves, "status": current.status.value}


def _times(call: Callable, device: str, warmups: int, repeats: int) -> dict:
    for _ in range(warmups):
        call()
    synchronize(device)
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        call()
        synchronize(device)
        times.append((perf_counter_ns() - start) / 1e6)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


@torch.inference_mode()
def verify_equivalence(
    original: PuzzlePolicyNetwork,
    restored: PuzzlePolicyNetwork,
    boards: list[PuzzleBoard],
    device: str,
) -> dict:
    """Compare logits, legal probabilities and selected actions on the same device."""
    if model_fingerprint(original) != model_fingerprint(restored):
        raise ValueError("Export changed the original weights")
    maximum = 0.0
    for board in boards:
        inputs, legal = board_inputs([board], device)
        a, b = original(inputs), restored(inputs)
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(masked_probabilities(a, legal), masked_probabilities(b, legal))
        torch.testing.assert_close(greedy_action(a, legal), greedy_action(b, legal))
        maximum = max(maximum, (a - b).abs().max().item())
    return {"boards": len(boards), "max_absolute_logit_difference": maximum}


@torch.inference_mode()
def benchmark_model(
    model: PuzzlePolicyNetwork, examples: dict[int, list[PuzzleBoard]], device: str, settings: dict
) -> list[dict]:
    """Measure warmed resident forward batches and observable end-to-end decisions."""
    rows = []
    for size in settings["sizes"]:
        pool = examples[size]
        for batch in settings["batches"]:
            boards = [pool[i % len(pool)] for i in range(batch)]
            rows.append(_benchmark_case(model, boards, device, settings))
    return rows


def _benchmark_case(
    model: PuzzlePolicyNetwork, boards: list[PuzzleBoard], device: str, settings: dict
) -> dict:
    use_cuda = device == "cuda"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    features, _ = board_inputs(boards, device)
    warmups, repeats = settings["warmups"], settings["repeats"]
    forward = _times(partial(model, features), device, warmups, repeats)
    encoding = _times(lambda: np.stack([encode_state(b) for b in boards]), "cpu", warmups, repeats)

    def decision():
        inputs, legal = board_inputs(boards, device)
        logits = model(inputs)
        return greedy_action(logits, legal).cpu(), masked_probabilities(logits, legal).cpu()

    end_to_end = _times(decision, device, warmups, repeats)
    return {
        "device": device,
        "size": boards[0].size,
        "batch": len(boards),
        "forward": forward,
        "encoding": encoding,
        "end_to_end": end_to_end,
        "forward_boards_per_second": len(boards) * 1000 / forward["median_ms"],
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if use_cuda else None,
    }


def model_card(analysis: dict, identity: dict) -> str:
    state = analysis["state_metrics"]["v2d"]["all"]
    result = analysis["policies"]["v2d"]
    interval = analysis["statistics"]["wilson_ci95"]
    return f"""# PuzzlePilot-Net V2-D, version 2-D.1

This spatial residual CNN has {identity["parameters"]:,} FP32 parameters and emits one score
per cell. It accepts PuzzlePilot feature schema 1 inputs with observable regions and placements.
The engine supplies legal actions and the model ranks those actions for greedy puzzle play.

The selected seed-42 model initialized from frozen V1 and fine-tuned on the 67,456 combined
v1.0 training states from 4,000 puzzles. Training used 4,500 AdamW updates, batch size 32,
learning rate and weight decay 1e-4, gradient clipping 1.0, and equal weights on masked
soft-target cross-entropy and set NLL. Phase 6C selected the condition using validation and
predeclared seed 42 as its representative.

Independent v1.0 evaluation used 6,000 labeled states and 500 puzzles. One greedy rollout per
puzzle started empty and ran to a terminal outcome. The model solved {int(result["solved"])}/500
({result["solve_rate"]:.2%}, Wilson 95% interval {interval[0]:.2%} to {interval[1]:.2%}).
Action top-1 was {state["top1_accuracy"]:.2%}, correct probability mass was
{state["correct_mass"]:.2%}, and uniform-target KL was {state["kl_divergence"]:.6f}.

The artifact is intended for local play and research on the project's original constraint
puzzles. Greedy mistakes can lead to dead ends. The measurements describe one training seed
and the project's generated puzzle distribution. Policy probabilities rank moves and can
assign mass to several correct actions. The evaluation requires no solver during decisions.

The portable weights can be loaded with the project's Python and PyTorch environment on CPU
or CUDA. CUDA is optional for inference. See the Phase 6D dashboard for resource measurements.

- Original checkpoint SHA-256 `{identity["sha256"]}`
- Exported model SHA-256 `{{model_sha256}}`
- Model tensor fingerprint `{identity["tensor_sha256"]}`
"""


def export_and_benchmark(directory: Path, artifact: Path = ARTIFACT) -> dict:
    """Export and verify the locked model and measure CPU and CUDA on validation boards."""
    protocol = read_json(directory / "evaluation_protocol.json")
    analysis = read_json(directory / "analysis.json")
    settings = protocol["design"]["benchmark"]
    torch.set_num_threads(protocol["environment"]["threads"])
    model, identity = load_final_model("v2d", "cpu")
    if identity != protocol["design"]["checkpoints"]["v2d"]:
        raise ValueError("Export source differs from the frozen protocol")
    export_artifact(artifact, model, identity, model_card(analysis, identity))
    examples = {size: [] for size in settings["sizes"]}
    for puzzle in public_puzzles(DATASET, "validation").values():
        if puzzle.size in examples:
            examples[puzzle.size].append(PuzzleBoard(puzzle.regions))
    verification_boards = [board for boards in examples.values() for board in boards[:4]]
    for board in verification_boards.copy():
        partial = board.copy()
        action = int(np.flatnonzero(board.get_action_mask())[0])
        partial.place_queen(*decode_action(action, board.size))
        verification_boards.append(partial)
    rows = []
    verification = {}
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("The frozen resource benchmark requires CUDA")
        original = model.to(device)
        restored = load_artifact(artifact, device)
        verification[device] = verify_equivalence(original, restored, verification_boards, device)
        del restored
        rows.extend(benchmark_model(original, examples, device, settings))
        model.to("cpu")
    result = {
        "protocol_sha256": analysis["protocol_sha256"],
        "artifact": artifact.as_posix(),
        "export_bytes": (artifact / "model.pt").stat().st_size,
        "export_sha256": sha256_file(artifact / "model.pt"),
        "checkpoint_bytes": Path(identity["path"]).stat().st_size,
        "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "verification": verification,
        "settings": settings,
        "rows": rows,
    }
    write_json(directory / "resources.json", result)
    return result

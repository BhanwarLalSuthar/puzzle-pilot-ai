"""Inspect PuzzlePilot-Net V1 on real batches and check diagnostic gradients."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.loaders import make_loader
    from puzzle_pilot.data.storage import read_puzzles
    from puzzle_pilot.environment import PuzzleBoard, decode_action, render_board
    from puzzle_pilot.models import (
        PolicyConfig,
        PuzzlePolicyNetwork,
        greedy_action,
        masked_probabilities,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument("--config", type=Path, default=Path("configs/models/puzzlepilot_v1.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(torch.cuda.get_device_name())
    config = PolicyConfig.load(args.config)
    model = PuzzlePolicyNetwork(config).to(device).eval()
    print("Randomly initialized, untrained policy. Displayed choices are diagnostic.")
    print(json.dumps(asdict(config), indent=2))
    print(model)
    print(
        f"Device {model.head.weight.device}, precision {model.head.weight.dtype}, "
        f"{model.trainable_parameter_count():,} trainable parameters, "
        f"{model.parameter_bytes():,} parameter bytes"
    )
    for name, count in model.parameter_breakdown().items():
        print(f"  {name}: {count:,}")

    loader = make_loader(args.dataset, "train")
    examples = {}
    with torch.inference_mode():
        for batch in loader:
            size = int(batch["board_size"][0])
            if size in examples:
                continue
            if not bool((batch["board_size"] == size).all()):
                raise RuntimeError("Expected a homogeneous batch")
            features = batch["features"].to(device)
            legal = batch["legal_action_mask"].to(device)
            logits = model(features)
            probs = masked_probabilities(logits, legal)
            if (
                logits.shape != legal.shape
                or logits.dtype != features.dtype
                or logits.device != features.device
            ):
                raise RuntimeError("Output shape, dtype or device differs")
            if not (
                torch.isfinite(logits).all()
                and (probs[~legal] == 0).all()
                and torch.allclose(probs.sum(1), torch.ones_like(probs[:, 0]))
            ):
                raise RuntimeError("Raw logits or legal probabilities failed validation")
            print(f"Real {size}x{size}: {tuple(features.shape)} -> {tuple(logits.shape)}")
            examples[size] = batch
            if len(examples) == 5:
                break
        if set(examples) != set(range(4, 9)):
            raise RuntimeError("Expected real training batches for sizes 4 through 8")
        for size in (4, 9, 10):
            source = (
                examples[4]["features"][:1].to(device)
                if size == 4
                else torch.rand(
                    1, 10, size, size, generator=torch.Generator().manual_seed(size)
                ).to(device)
            )
            result = model(source)
            if result.shape != (1, size**2) or not torch.isfinite(result).all():
                raise RuntimeError("Single-item forward check failed")
            print(
                f"Batch one ({'real' if size == 4 else 'synthetic'}): "
                f"{tuple(source.shape)} -> {tuple(result.shape)}"
            )

        example = examples[6]
        index = int(example["puzzle_index"][0])
        record = read_puzzles(args.dataset / "puzzles.jsonl")[index]
        board = PuzzleBoard(record["regions"])
        for action in example["features"][0, 0].flatten().nonzero().flatten().tolist():
            board.place_queen(*decode_action(action, board.size))
        print(f"Training observation, puzzle {index}:\n{render_board(board)}")
        logits = model(example["features"][:1].to(device))
        legal = example["legal_action_mask"][:1].to(device)
        probs = masked_probabilities(logits, legal)[0]
        print("Initial raw logits:", logits.round(decimals=4).tolist()[0])
        print("Legal action mask:", legal.to(torch.int).tolist()[0])
        print("Masked probability grid:")
        for row in probs.reshape(6, 6).tolist():
            print("  " + " ".join(f"{value:.4f}" for value in row))
        legal_ids = legal[0].nonzero().flatten()
        count = min(5, legal_ids.numel())
        best = probs[legal_ids].topk(count).indices
        print(
            "Top legal actions (ID, row/col, probability):",
            [
                (idx, decode_action(idx, 6), round(probs[idx].item(), 6))
                for idx in legal_ids[best].tolist()
            ],
        )
        print("Greedy legal action:", greedy_action(logits, legal).item())

    # Use raw legal logits as a temporary scalar to probe connectivity.
    model.train()
    snapshots = {name: param.detach().clone() for name, param in model.named_parameters()}
    features = examples[6]["features"].to(device)
    legal = examples[6]["legal_action_mask"].to(device)
    model(features)[legal].mean().backward()
    for name, part in [
        ("stem", model.stem),
        *[(f"trunk.{i}", block) for i, block in enumerate(model.trunk)],
        ("head", model.head),
    ]:
        grads = [p.grad for p in part.parameters()]
        if any(g is None or not torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f"Missing or nonfinite gradients in {name}")
        norm = sum(g.detach().norm().item() ** 2 for g in grads) ** 0.5
        if norm == 0:
            raise RuntimeError(f"No gradient reached {name}")
        print(f"Diagnostic gradient L2 {name}: {norm:.6f}")
    if not all(torch.equal(snapshots[name], param) for name, param in model.named_parameters()):
        raise RuntimeError("Diagnostic backward changed model parameters")
    model.zero_grad(set_to_none=True)
    print("Diagnostic backward passed. Weights identical and gradients cleared.")
    if device == "cuda":
        torch.cuda.synchronize()
        del model, snapshots, grads, part
        del features, legal, result, source, logits, probs, legal_ids, best
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

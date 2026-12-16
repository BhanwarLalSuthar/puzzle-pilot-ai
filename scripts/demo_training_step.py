"""Demonstrate the first AdamW update and an exact checkpoint continuation."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from _supervised_diagnostics import configure, new_model, region_lookup
    from puzzle_pilot.data.loaders import LoaderConfig, make_loader
    from puzzle_pilot.training import (
        SupervisedConfig,
        decision_slices,
        evaluation_step,
        load_checkpoint,
        make_adamw,
        save_checkpoint,
        train_step,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument(
        "--model-config", type=Path, default=Path("configs/models/puzzlepilot_v1.json")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/training/supervised_v1.json"))
    args = parser.parse_args()
    config = SupervisedConfig.load(args.config)
    device = configure(config.seed)
    loader = make_loader(
        args.dataset,
        "train",
        LoaderConfig(
            batch_size=config.batch_size,
            seed=config.seed,
            board_sizes=(6,),
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
        ),
        verification="none",
    )
    batch = next(iter(loader))
    slices = decision_slices(batch, region_lookup(args.dataset))
    model = new_model(args.model_config, config, device)
    optimizer = make_adamw(model, config)
    snapshots = [p.detach().clone() for p in model.parameters()]
    result = train_step(model, optimizer, batch, device, config, slices=slices)
    initial = result.metrics["all"]
    after = evaluation_step(model, batch, device, slices=slices)["all"]
    changes = [
        (p.detach() - original).norm().item()
        for p, original in zip(model.parameters(), snapshots, strict=True)
    ]
    updated = sum(change > 0 for change in changes)
    if not updated:
        raise RuntimeError("Expected nonzero parameter updates")
    print(
        f"{model.config.name}: {model.trainable_parameter_count():,} parameters, {device}, "
        f"seed {config.seed}, {batch['features'].shape[0]} states on 6x6"
    )
    for label, metrics in (("Before", initial), ("After", after)):
        print(
            f"{label}: CE {metrics.cross_entropy:.8f}, H {metrics.target_entropy:.8f}, "
            f"KL {metrics.kl_divergence:.8f}, top1 {metrics.top1_accuracy:.2%}, "
            f"correct mass {metrics.correct_mass:.2%}"
        )
    print(
        f"Gradient L2 {result.gradient_norm_before.item():.6f} before, "
        f"{result.gradient_norm_after.item():.6f} after clipping, lr {result.learning_rate:g}."
    )
    update_norm = sum(change**2 for change in changes) ** 0.5
    print(f"Updated {updated}/{len(changes)} tensors, update L2 {update_norm:.8f}")

    for _ in range(2):
        train_step(model, optimizer, batch, device, config, strict=False, collect_metrics=False)
    with TemporaryDirectory(prefix="puzzlepilot-diagnostic-") as directory:
        checkpoint = Path(directory) / "tiny-batch-diagnostic.pt"
        fingerprint = loader.dataset.semantic_fingerprint
        save_checkpoint(
            checkpoint,
            model,
            optimizer,
            config,
            global_step=3,
            dataset_fingerprint=fingerprint,
            purpose="tiny-batch-diagnostic",
        )
        restored = load_checkpoint(
            checkpoint,
            map_location=device,
            dataset_fingerprint=fingerprint,
            expected_model_config=model.config,
        )
        with torch.inference_mode():
            features = batch["features"].to(device)
            torch.testing.assert_close(
                model.eval()(features), restored.model.eval()(features), rtol=0, atol=0
            )
        for original, loaded in zip(
            optimizer.state.values(),
            restored.optimizer.state.values(),
            strict=True,
        ):
            assert original.keys() == loaded.keys()
            for key in original:
                torch.testing.assert_close(original[key], loaded[key], rtol=0, atol=0)
        for net, opt in ((model, optimizer), (restored.model, restored.optimizer)):
            train_step(net, opt, batch, device, config, strict=False, collect_metrics=False)
        largest = max(
            (a.detach() - b.detach()).abs().max().item()
            for a, b in zip(model.parameters(), restored.model.parameters(), strict=True)
        )
        for a, b in zip(model.parameters(), restored.model.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
        print(
            f"Checkpoint at step {restored.global_step}: identical logits and optimizer state. "
            f"Next-step maximum parameter difference {largest:.3g}. Temporary artifact removed."
        )


if __name__ == "__main__":
    main()

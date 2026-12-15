"""Check complete CPU loading and one CUDA transfer at every pilot board size."""

import argparse
import sys
from pathlib import Path

import torch


def main() -> None:
    """Print one example per size while checking every batch in all three splits."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.loaders import DEVICE_FIELDS, make_loaders, transfer_batch
    from puzzle_pilot.data.storage import read_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    args = parser.parse_args()
    manifest = read_json(args.dataset / "manifest.json")
    loaders = make_loaders(args.dataset)
    print(f"Dataset {manifest['dataset_version']} ({manifest['semantic_fingerprint']})")
    cuda = torch.cuda.is_available()
    if cuda:
        print(f"CUDA: {torch.cuda.get_device_name()} (PyTorch runtime {torch.version.cuda})")
    else:
        print(
            f"CUDA unavailable: torch {torch.__version__}, runtime {torch.version.cuda}, "
            f"visible devices {torch.cuda.device_count()}. Continuing CPU checks."
        )
    examples = set()
    for split, loader in loaders.items():
        seen = set()
        batches = 0
        for batch in loader:
            sizes = batch["board_size"]
            size = int(sizes[0])
            if not bool((sizes == size).all()):
                raise RuntimeError("Mixed board sizes in a batch")
            ids = batch["state_id"]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise RuntimeError(f"Repeated sample in {split}")
            seen.update(ids)
            batches += 1
            if split == "train" and size not in examples:
                examples.add(size)
                print(
                    f"  {size}x{size}: "
                    + ", ".join(
                        f"{key} {tuple(batch[key].shape)} {batch[key].dtype} {batch[key].device}"
                        for key in DEVICE_FIELDS
                    )
                )
                legal = batch["legal_action_mask"].sum(dim=1)
                correct = batch["correct_action_mask"].sum(dim=1)
                sums = batch["target_distribution"].sum(dim=1)
                print(
                    f"    legal {int(legal.min())}..{int(legal.max())}, "
                    f"correct {int(correct.min())}..{int(correct.max())}, "
                    f"target sums {float(sums.min()):.6f}..{float(sums.max()):.6f}"
                )
                if cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    moved = transfer_batch(batch, "cuda")
                    for key in DEVICE_FIELDS:
                        if (
                            moved[key].device.type != "cuda"
                            or moved[key].dtype != batch[key].dtype
                            or not torch.equal(moved[key].cpu(), batch[key])
                        ):
                            raise RuntimeError(f"CUDA transfer mismatch in {key}")
                    support = moved["correct_action_mask"] & moved["legal_action_mask"]
                    totals = moved["target_distribution"].sum(dim=1)
                    if not torch.equal(support, moved["correct_action_mask"]) or not torch.allclose(
                        totals, torch.ones_like(totals)
                    ):
                        raise RuntimeError("CUDA supervision check failed")
                    torch.cuda.synchronize()
                    print(
                        f"    CUDA verified: allocated {torch.cuda.memory_allocated():,} B, "
                        f"reserved {torch.cuda.memory_reserved():,} B, "
                        f"peak allocated {torch.cuda.max_memory_allocated():,} B"
                    )
                    del moved, support, totals
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
        expected = sum(
            counts[split]["samples"] for counts in manifest["counts_by_size_and_split"].values()
        )
        if len(seen) != expected or batches != len(loader):
            raise RuntimeError(f"Incorrect sample or batch count in {split}")
        print(f"{split}: verified {len(seen)} / {expected} samples in {batches} batches")
    if cuda:
        print(
            f"CUDA after release: {torch.cuda.memory_allocated():,} B allocated, "
            f"{torch.cuda.memory_reserved():,} B reserved"
        )


if __name__ == "__main__":
    main()

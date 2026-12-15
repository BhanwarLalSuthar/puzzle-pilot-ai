"""Stable random streams and deterministic puzzle-level split assignment."""

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from fractions import Fraction
from hashlib import sha256

from .dataset_config import SPLITS


def derive_seed(master_seed: int, purpose: str, *identifiers: str | int) -> int:
    """Derive a 128-bit seed by hashing unambiguous domain-separated JSON."""
    payload = json.dumps(
        ["puzzle-pilot/dataset/1", master_seed, purpose, *identifiers], separators=(",", ":")
    ).encode("utf-8")
    return int.from_bytes(sha256(payload).digest()[:16], "big")


def split_counts(total: int, ratios: tuple[float, float, float]) -> dict[str, int]:
    """Use largest remainder rounding with ties ordered train, validation, test."""
    exact = [Fraction(str(ratio)) * total for ratio in ratios]
    counts = [int(quota) for quota in exact]
    order = sorted(range(len(SPLITS)), key=lambda i: (counts[i] - exact[i], i))
    for index in order[: total - sum(counts)]:
        counts[index] += 1
    return dict(zip(SPLITS, counts, strict=True))


def assign_splits(
    puzzles: Iterable[tuple[int, str]],
    master_seed: int,
    ratios: tuple[float, float, float],
    *,
    retained: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Assign canonical fingerprints by size while honoring explicitly retained splits."""
    locked = dict(retained or {})
    by_size: dict[int, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for size, fingerprint in puzzles:
        if fingerprint in seen:
            raise ValueError(f"Duplicate canonical puzzle: {fingerprint}")
        seen.add(fingerprint)
        by_size[size].append(fingerprint)
    if not locked.keys() <= seen:
        raise ValueError("Retained split assignments must refer to included puzzles")
    assignments = dict(locked)
    for size, fingerprints in sorted(by_size.items()):
        quotas = split_counts(len(fingerprints), ratios)
        for fingerprint in fingerprints:
            if fingerprint in locked:
                split = locked[fingerprint]
                if split not in quotas or quotas[split] == 0:
                    raise ValueError(f"Retained assignments exceed the {size}x{size} {split} quota")
                quotas[split] -= 1
        remaining = [fp for fp in fingerprints if fp not in locked]
        remaining.sort(key=lambda fp: (derive_seed(master_seed, "split", size, fp), fp))
        slots = [split for split in SPLITS for _ in range(quotas[split])]
        assignments.update(zip(remaining, slots, strict=True))
    return assignments

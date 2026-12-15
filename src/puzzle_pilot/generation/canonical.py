"""Stable layout identities under region relabeling and square symmetries."""

import json
from hashlib import sha256

import numpy as np
from numpy.typing import ArrayLike

from puzzle_pilot.environment.rules import is_integer


def canonical_layout(regions: ArrayLike) -> tuple[int, ...]:
    """Return size followed by the smallest normalized row-major layout.

    Accept a nonempty square matrix of non-negative integer labels. Structural
    puzzle validation, including connectivity, belongs to PuzzleBoard.
    """
    layout = np.asarray(regions, dtype=object)
    if layout.ndim != 2 or not len(layout) or layout.shape[0] != layout.shape[1]:
        raise ValueError("Canonical identity requires a nonempty square layout")
    if any(not is_integer(label) or label < 0 for label in layout.flat):
        raise ValueError("Canonical identity requires non-negative integer labels")

    candidates = []
    for base in (layout, np.fliplr(layout)):
        for quarter_turns in range(4):
            labels: dict[int, int] = {}
            normalized = tuple(
                labels.setdefault(int(label), len(labels))
                for label in np.rot90(base, quarter_turns).flat
            )
            candidates.append(normalized)
    return (len(layout), *min(candidates))


def layout_fingerprint(identity: tuple[int, ...]) -> str:
    """Hash the canonical identity using compact JSON and SHA-256."""
    encoded = json.dumps(identity, separators=(",", ":")).encode("ascii")
    return sha256(encoded).hexdigest()


def puzzle_fingerprint(regions: ArrayLike) -> str:
    """Return the same fingerprint for equivalent square region layouts."""
    return layout_fingerprint(canonical_layout(regions))

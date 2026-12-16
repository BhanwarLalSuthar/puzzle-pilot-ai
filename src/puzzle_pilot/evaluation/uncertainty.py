"""Wilson and size-stratified percentile intervals with puzzles as sampling units."""

from collections.abc import Mapping
from math import sqrt
from statistics import NormalDist

import numpy as np

type Values = Mapping[str, tuple[float, int]]


def wilson(successes: int, trials: int, confidence: float = 0.95) -> list[float]:
    """Compute a two-sided Wilson score interval for a single solve proportion."""
    if not 0 <= successes <= trials or trials <= 0 or not 0 < confidence < 1:
        raise ValueError("Expected a valid binomial count and confidence level")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / trials
    scale = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / scale
    margin = z * sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / scale
    return [
        0.0 if successes == 0 else center - margin,
        1.0 if successes == trials else center + margin,
    ]


class PuzzleBootstrap:
    """Use one reproducible set of stratified puzzle draws across metrics and policies."""

    def __init__(self, sizes: Mapping[str, int], *, seed: int, resamples: int = 10000) -> None:
        if not sizes or resamples < 1:
            raise ValueError("Bootstrap needs puzzles and at least one resample")
        self.ids = sorted(sizes, key=lambda key: (sizes[key], key))
        self.resamples = resamples
        rng = np.random.default_rng(seed)
        groups = [
            np.array([i for i, key in enumerate(self.ids) if sizes[key] == size])
            for size in sorted(set(sizes.values()))
        ]
        self.draws = np.concatenate(
            [group[rng.integers(len(group), size=(resamples, len(group)))] for group in groups],
            axis=1,
        )

    def interval(self, values: Values, *, minimum_puzzles: int = 5) -> dict:
        """Bootstrap a ratio of summed puzzle-level numerators and denominators."""
        if set(values) != set(self.ids):
            raise ValueError("Bootstrap values must align to all scheduled puzzle IDs")
        counts = np.array([values[key][1] for key in self.ids])
        totals = np.array([values[key][0] for key in self.ids])
        valid = np.count_nonzero(counts)
        samples = int(counts.sum())
        estimate = float(totals.sum() / samples) if samples else None
        interval = draws = None
        if valid >= minimum_puzzles:
            weights = counts[self.draws].sum(axis=1)
            numerators = totals[self.draws].sum(axis=1)
            scores = numerators[weights > 0] / weights[weights > 0]
            draws = len(scores)
            interval = np.percentile(scores, [2.5, 97.5]).tolist()
        return {
            "estimate": estimate,
            "ci95": interval,
            "puzzles": int(valid),
            "samples": samples,
            "valid_resamples": draws,
        }

    def paired(self, primary: Mapping[str, float], comparison: Mapping[str, float]) -> dict:
        """Pair per-puzzle means by identity before estimating the difference."""
        if set(primary) != set(comparison) or set(primary) != set(self.ids):
            raise ValueError("Paired policies must cover the same puzzle IDs")
        pairs = {key: primary[key] - comparison[key] for key in self.ids}
        result = self.interval({key: (delta, 1) for key, delta in pairs.items()})
        return result | {
            "primary_favored": sum(v > 0 for v in pairs.values()),
            "comparison_favored": sum(v < 0 for v in pairs.values()),
            "equal": sum(v == 0 for v in pairs.values()),
            "pairs": {
                key: {"primary": primary[key], "comparison": comparison[key], "delta": delta}
                for key, delta in pairs.items()
            },
        }

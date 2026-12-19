"""Freeze playable geometry before running any Phase 8C policy."""

from puzzle_pilot.api.game import EXCLUDED, generate_board
from puzzle_pilot.generation.canonical import puzzle_fingerprint

TRIALS = [
    ("classical", None),
    ("rl-sampled", 42),
    ("supervised-greedy", None),
    ("rl-hybrid", None),
    ("rl-sampled", 43),
    ("rl-greedy", None),
    ("supervised-hybrid", None),
    ("rl-sampled", 44),
]
PAIRS = [
    ["supervised-greedy", "rl-greedy"],
    ["supervised-hybrid", "rl-hybrid"],
    ["classical", "supervised-hybrid"],
    ["classical", "rl-hybrid"],
]


def inventory(previous: set[str]) -> list[dict]:
    """Use only public board geometry from the same seeded factory as the local app."""
    seen = set(EXCLUDED) | previous
    puzzles = []
    for size in range(4, 9):
        count = 0
        for seed in range(83000, 93000):
            regions = generate_board(size, seed).regions.tolist()
            fingerprint = puzzle_fingerprint(regions)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            puzzles.append(dict(size=size, seed=seed, regions=regions, fingerprint=fingerprint))
            count += 1
            if count == 20:
                break
        else:
            raise RuntimeError(f"Insufficient distinct size {size} layouts")
    return puzzles


def schedule(puzzles: list[dict]) -> list[dict]:
    """Rotate the eight arms one position each puzzle. Keep trial identity stable."""
    jobs = []
    for i, puzzle in enumerate(puzzles):
        shift = i % len(TRIALS)
        for mode, seed in TRIALS[shift:] + TRIALS[:shift]:
            jobs.append(
                dict(
                    episode_id=f"{i:03}-{mode}" + (f"-{seed}" if seed else ""),
                    slot=i,
                    mode=mode,
                    sampling_seed=seed,
                    fingerprint=puzzle["fingerprint"],
                )
            )
    return jobs

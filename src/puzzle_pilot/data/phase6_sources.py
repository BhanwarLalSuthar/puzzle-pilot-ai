"""Freeze prior artifacts by bytes and extract canonical exclusions."""

from pathlib import Path

from puzzle_pilot.training.run_files import write_json

from .integrity import sha256_file
from .storage import read_json, read_puzzles

PILOT = Path("datasets/v0.1")
PRIMARY = Path("experiments/supervised_v1_seed42/checkpoints/best_kl.pt")
PRIMARY_SHA256 = "feb6208dcc868dad0a7efdc4ee8fc7fb7a34d54e3136753ba7490e3993703132"
ORIGINALS = (
    PILOT,
    Path("experiments/phase5a"),
    PRIMARY.parent.parent,
    Path("experiments/phase5c_heldout_seed42"),
)


def source_snapshot() -> dict:
    """Hash immutable inputs without decoding any old evaluation traces or labels."""
    for root in ORIGINALS:
        if not root.is_dir():
            raise FileNotFoundError(root)
    files = {
        item.as_posix(): sha256_file(item)
        for root in ORIGINALS
        for item in sorted(root.rglob("*"))
        if item.is_file()
    }
    if files[PRIMARY.as_posix()] != PRIMARY_SHA256:
        raise ValueError("Primary frozen checkpoint SHA-256 differs from Phase 5C")
    prior = sorted({p["fingerprint"] for p in read_puzzles(PILOT / "puzzles.jsonl")})
    if len(prior) != 500:
        raise ValueError("Expected the 500 canonical v0.1 puzzle identities")
    return {"files": files, "excluded_puzzles": prior}


def freeze_sources(directory: Path) -> dict:
    """Write the prior-artifact lock once and check it on every later invocation."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "original_artifacts.json"
    current = source_snapshot()
    if path.exists():
        if read_json(path) != current:
            raise ValueError("A frozen input artifact has changed")
    else:
        write_json(path, current)
    return current

"""Build once from the reserved contract, separating geometry and scoring metadata."""

import re
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from puzzle_pilot.data.builder import _record
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.generation import PuzzleGenerator
from puzzle_pilot.generation.benchmark import STRATEGIES
from puzzle_pilot.generation.canonical import puzzle_fingerprint
from puzzle_pilot.solvers import BacktrackingSolver
from puzzle_pilot.training.run_files import write_json

from .independent import CFG, CONFIG, OUT, ROOT, identities, models, require, setup


def quotas(total: int, weights: dict) -> dict:
    products = {k: v * total for k, v in weights.items()}
    result = {k: v // 100 for k, v in products.items()}
    for k in sorted(products, key=lambda k: (-(products[k] % 100), k))[
        : total - sum(result.values())
    ]:
        result[k] += 1
    return dict(sorted(result.items()))


def verify(rows, prior):
    seen = set(prior)
    solver = BacktrackingSolver()
    for i, r in enumerate(rows):
        b = PuzzleBoard(r["regions"])
        f = puzzle_fingerprint(b.regions)
        require(
            f == r["fingerprint"]
            and f not in seen
            and b.size == r["board_size"]
            and r["split"] == "test"
            and i == r["puzzle_index"],
            "Isolation or layout error",
        )
        seen.add(f)
        require(solver.count_solutions(b, limit=2) == 1, "Not unique")
        for a in r["audit"]["solution_action_ids"]:
            b.place_queen(*divmod(a, b.size))
        require(b.is_solved(), "Bad audit")
    require(
        {n: sum(r["board_size"] == int(n) for r in rows) for n in CFG["counts_by_size"]}
        == CFG["counts_by_size"]
        and len(rows) == 500,
        "Quota failure",
    )


def build():
    setup()
    plan = OUT / "evaluation_protocol.json"
    protocol = read_json(plan)
    require(
        sha256_file(CONFIG) == protocol["config_sha256"]
        and identities(models()) == protocol["checkpoints"],
        "Protocol mismatch",
    )
    prior = set()
    for path in CFG["canonical_exclusion"]["all_splits_of"]:
        with Path(path).open(encoding="utf8") as file:
            for line in file:
                prior.add(re.search(r'"fingerprint":"([a-f0-9]{64})"', line)[1])
    ROOT.mkdir()
    seen = prior.copy()
    rows = []
    groups = []
    start = perf_counter()
    for key, total in CFG["counts_by_size"].items():
        n = int(key)
        for mode, count in quotas(total, CFG["mixture_percent_by_size"][key]).items():
            seed = derive_seed(CFG["generation_seed"], CFG["dataset_version"], n, mode)
            batch = PuzzleGenerator(seed, **STRATEGIES[mode]).generate_batch(
                count,
                size=n,
                exclude_fingerprints=seen,
                max_attempts=CFG["max_attempts_per_size_and_mode"],
                max_seconds=CFG["max_seconds_per_size_and_mode"],
                require_unique=True,
            )
            groups.append(
                dict(
                    size=n,
                    mode=mode,
                    requested=count,
                    seed=seed,
                    stats=asdict(batch.stats),
                    stop=batch.stop_reason,
                )
            )
            print(n, mode, len(batch.puzzles), count, flush=True)
            write_json(OUT / "generation.json", groups)
            require(len(batch.puzzles) == count, "Generation budget exhausted")
            for puzzle in batch.puzzles:
                row = _record(puzzle)
                row.update(puzzle_index=len(rows), split="test")
                row["generation_config"].update(strategy=mode, **STRATEGIES[mode])
                seen.add(row["fingerprint"])
                rows.append(row)
    write_json(ROOT / "audit.json", rows)
    verify(read_json(ROOT / "audit.json"), prior)
    write_json(ROOT / "layouts.json", {r["fingerprint"]: r["regions"] for r in rows})
    write_json(
        ROOT / "manifest.json",
        dict(
            protocol=sha256_file(plan),
            excluded=len(prior),
            groups=groups,
            seconds=perf_counter() - start,
            files={f: sha256_file(ROOT / f) for f in ("layouts.json", "audit.json")},
        ),
    )
    write_json(
        OUT / "benchmark_manifest.json",
        dict(path=str(ROOT / "manifest.json"), sha256=sha256_file(ROOT / "manifest.json")),
    )


if __name__ == "__main__":
    build()

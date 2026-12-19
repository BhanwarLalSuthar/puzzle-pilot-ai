"""Run Phase 7H.2 from the repository root with the existing virtual environment."""

import csv
import io
import json
import os
import platform
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.search_benchmark import (
    COUNTS,
    FALLBACK,
    LIMITS,
    MODES,
    REFERENCES,
    TARGETS,
    comparisons,
    configurations,
    fallback,
    measure,
    select,
    summarize,
)
from puzzle_pilot.evaluation.search_pool import (
    INVENTORIES,
    ROOT,
    development_boards,
    generation_plan,
)
from puzzle_pilot.search import Policy, Status
from puzzle_pilot.search.policy import EXPORTS
from puzzle_pilot.solvers import BacktrackingSolver
from puzzle_pilot.training.run_files import atomic_text, run_lock, write_json
from smoke_neural_search import peak_mib

OUT = Path("experiments/phase7h2")
SEED = 728031
BOOTSTRAP = 728033
GENERATION = 728039
RESOURCE = dict(
    indices_per_size=4,
    warmups=5,
    repeats=30,
    cache_repeats=3,
    sizes=[4, 6, 8],
    batches=[1, 8],
    cache_strategies=["full", "hybrid", "beam-8"],
)
LARGE = dict(sizes=[9, 10], count=20, attempts=1000, seconds=20, mode="delayed", seed=728041)


def content_hashes():
    """Check historical artifacts without reading consumed label shards or audits."""
    items = {}
    for folder in ("artifacts", "checkpoints", "datasets", "experiments", ".vscode"):
        for path in sorted(Path(folder).rglob("*")):
            if not path.is_file() or any(root in path.parents for root in (OUT, ROOT)):
                continue
            # Historical evaluation outputs can contain retrospective test labels.
            sealed = (
                folder == "datasets"
                and ("test" in path.parts or path.name == "audit.json")
                or folder == "experiments"
                and any(part.startswith(("phase5c", "phase6d", "phase7g")) for part in path.parts)
                and path.suffix != ".pt"
            )
            if sealed:
                stat = path.stat()
                items[path.as_posix()] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            else:
                items[path.as_posix()] = sha256_file(path)
    return items


def frozen(path, value):
    # Compare JSON representations so tuple and integer-key serialization is stable on resume.
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen artifact differs: {path}")
    else:
        write_json(path, value)
    return value


def protocol(boards, policies):
    from dataclasses import asdict

    return dict(
        phase="7H.2",
        command=sys.orig_argv,
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        system=platform.platform(),
        cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
        device="cpu",
        threads=2,
        cuda_device=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        seeds=dict(process=SEED, bootstrap=BOOTSTRAP, generation=GENERATION),
        exports={
            name: dict(
                folder=folder,
                checksums_sha256=digest,
                files=read_json(Path("artifacts") / folder / "checksums.json"),
                tensor_sha256=model_fingerprint(policies[name].model),
            )
            for name, (folder, digest) in EXPORTS.items()
        },
        development=dict(
            split="v1.0 validation",
            counts=COUNTS,
            puzzle_ids=list(boards),
            semantic=read_json(Path("datasets/v1.0/manifest.json"))["semantic_fingerprint"],
        ),
        configs=configurations(),
        limits=asdict(LIMITS),
        practical_seconds=2,
        cache=True,
        memory="Bound expansions, generated edges, evaluations and DFS table. Beam width <=8.",
        timing=(
            "Resident CPU actors, FP32, two threads, TF32 off. "
            "One untimed ranking per size and actor on each split. Serial puzzle/config order; "
            "trace off. Wall latency includes external replay. "
            "Count pass omits deadline; its effort is primary, practical pass supplies latency. "
            "Ranking time includes legal score sorting and CPU output. "
            "Process memory is cumulative "
            "working-set peak; CUDA memory measured separately."
        ),
        primary=["verified completion", "practical CPU P95", "deterministic expanded nodes"],
        secondary=[
            "macro completion",
            "per-size completion",
            "median/mean/max latency",
            "search, cache and neural counters",
            "ranking overhead",
            "fallback",
            "process/device memory",
        ],
        selection=dict(
            targets=TARGETS,
            invalid=0,
            errors=0,
            verified=True,
            portable=True,
            order=["target eligibility", "descending solved", "P95", "median", "lexical"],
            pools=dict(
                A="greedy", B="top_k and beam", C="full and hybrid", D="all 17 configurations"
            ),
        ),
        fallback=dict(
            primary="B",
            neural_seconds=0.5,
            total_seconds=2,
            trigger=["BUDGET_EXHAUSTED", "RESTRICTED_SEARCH_EXHAUSTED"],
            secondary="classical",
            count_limits="same caps per stage",
        ),
        independent=dict(
            references=REFERENCES,
            candidates="deduplicated A/B/C/D plus cascade",
            timing="cpu",
            generation=generation_plan(GENERATION),
            version=ROOT.name,
            counts=COUNTS,
            inventory_sha256={p: sha256_file(Path(p)) for p in INVENTORIES},
            freeze_before_generation=True,
            consumed_after_evaluation=True,
        ),
        statistics=dict(
            resamples=10000,
            confidence=0.95,
            bootstrap="size-stratified paired puzzles",
            individual="Wilson",
            development_pairs=comparisons(),
            independent_pairs=(
                "each nonclassical case minus classical; RL-P2 greedy minus V2-D greedy"
            ),
            metrics=["verified", "latency_ms", "expanded", "backtracks", "ranking_ms"],
        ),
        resources=RESOURCE,
        larger=LARGE,
        replays=(
            "first 6x6 and 8x8 solved B records with backtracking, otherwise first solved; "
            "classical and B"
        ),
        failures=(
            "Keep every outcome. Recheck proof failures with expert and halt on contradictions, "
            "invalid placements or errors. No empirical exclusions."
        ),
    )


def warm(boards, policies):
    for n in COUNTS:
        board = next(b for b in boards.values() if b.size == n)
        for actor in policies.values():
            actor.rank(board)


def collect(stage, mode, boards, names, policies, candidate=None):
    """Atomically publish one completed configuration and reuse matching records."""
    directory = OUT / "progress"
    directory.mkdir(exist_ok=True)
    collected = {}
    specs = configurations()
    identity = sha256_file(OUT / "protocol.json")
    candidate_hash = sha256_file(OUT / "deployment_candidate.json") if candidate else None
    for name in names:
        path = directory / f"{stage}_{mode}_{name.replace(' ', '_')}.json"
        header = dict(
            protocol=identity,
            candidate=candidate_hash,
            stage=stage,
            mode=mode,
            strategy=name,
            puzzle_ids=list(boards),
        )
        if path.exists():
            checkpoint = read_json(path)
            if checkpoint["header"] != header:
                raise ValueError(f"Incompatible benchmark progress: {path}")
        else:
            start = perf_counter()
            rows = []
            for key, board in boards.items():
                if name == FALLBACK:
                    row = fallback(board, specs[candidate["selection"]["B"]["strategy"]], policies)
                else:
                    row, _ = measure(
                        board, specs[name], policies, seconds=2 if mode == "cpu" else None
                    )
                rows.append(row | dict(puzzle=key, size=board.size, strategy=name, mode=mode))
            checkpoint = dict(
                header=header,
                rows=rows,
                wall_seconds=perf_counter() - start,
                process_peak_mib=peak_mib(),
            )
            write_json(path, checkpoint)
            stats = summarize(rows)
            print(
                f"{stage} {mode} {name}: {stats['solved']}/{stats['attempted']}, "
                f"median {stats['latency']['median_ms']:.2f} ms",
                flush=True,
            )
        for row in checkpoint["rows"]:
            if row["status"] == Status.PROVEN_UNSOLVABLE:
                board = boards[row["puzzle"]]
                verified = BacktrackingSolver().count_solutions(board, limit=2)
                raise RuntimeError(f"Unexpected proof failure {row}; independent count {verified}")
            if row["status"] == "ERROR":
                raise RuntimeError(f"Invalid benchmark result retained at {path}: {row}")
        collected[name] = checkpoint
    return collected


def publish(stage, passes):
    summary = {
        mode: {
            name: summarize(run["rows"])
            | {
                "wall_seconds": run["wall_seconds"],
                "process_peak_mib": run["process_peak_mib"],
            }
            for name, run in runs.items()
        }
        for mode, runs in passes.items()
    }
    rows = [r for runs in passes.values() for run in runs.values() for r in run["rows"]]
    fields = sorted({field for row in rows for field in row})
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fields)
    writer.writeheader()
    writer.writerows(row | {"actions": json.dumps(row["actions"])} for row in rows)
    atomic_text(OUT / f"{stage}_results.csv", buffer.getvalue())
    write_json(OUT / f"{stage}_summary.json", summary)
    return summary


def develop(boards, policies, plan):
    warm(boards, policies)
    specs = plan["configs"]
    runs = {mode: collect("development", mode, boards, specs, policies) for mode in MODES}
    summary = publish("development", runs)
    selection = select(summary["cpu"], specs)
    chosen = list(
        dict.fromkeys([*(s["strategy"] for s in selection.values()), *REFERENCES, FALLBACK])
    )
    candidate = frozen(
        OUT / "deployment_candidate.json",
        dict(
            protocol_sha256=sha256_file(OUT / "protocol.json"),
            selection=selection,
            models=plan["exports"],
            limits=plan["limits"],
            seconds=plan["practical_seconds"],
            cache=plan["cache"],
            cpu_threads=plan["threads"],
            fallback=plan["fallback"],
            configurations={name: specs[name] for name in chosen if name != FALLBACK},
            independent=chosen,
        ),
    )
    runs["cpu"].update(collect("development", "cpu", boards, [FALLBACK], policies, candidate))
    summary = publish("development", runs)
    return runs, summary, candidate


def completed_run_matches() -> bool:
    """Check a completed run without rewriting its measurements or runtime."""
    path = OUT / "integrity.json"
    if not path.exists():
        return False
    integrity = read_json(path)
    manifest = ROOT / "manifest.json"
    consumed = ROOT / "consumed.json"
    expected = {OUT / name: digest for name, digest in integrity["output_sha256"].items()}
    expected.update(
        {
            manifest: integrity["manifest_sha256"],
            consumed: integrity["consumed_sha256"],
            ROOT / "layouts.json": read_json(manifest)["layouts_sha256"],
        }
    )
    if any(sha256_file(file) != digest for file, digest in expected.items()):
        raise ValueError("A completed Phase 7H.2 artifact differs from its recorded digest")
    return True


def main():
    start = perf_counter()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT.mkdir(exist_ok=True, parents=True)
    with run_lock(OUT):
        initial = frozen(OUT / "protected_before.json", content_hashes())
        boards = development_boards()
        policies = {name: Policy.load(name) for name in EXPORTS}
        plan = frozen(OUT / "protocol.json", protocol(boards, policies))
        if completed_run_matches():
            print("Completed Phase 7H.2 artifacts verified; existing measurements reused")
            return
        runs, summary, candidate = develop(boards, policies, plan)
        print("Frozen deployment:", candidate["selection"], flush=True)
        from finish_search_benchmark import finish

        finish(start, initial, boards, policies, plan, runs, summary, candidate)


if __name__ == "__main__":
    main()

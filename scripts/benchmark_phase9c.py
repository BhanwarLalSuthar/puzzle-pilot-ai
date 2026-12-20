"""Run the paired Phase 9C CPU integration benchmark and post-inference scoring."""

import csv
import itertools
import json
import platform
import sys
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
from statistics import median

import cv2
import numpy as np

from capture_phase9c import CAPTURES, REPORT, digest
from evaluate_board_detection import memory
from puzzle_pilot.search.actors import MODES, PROFILE  # noqa: E402
from puzzle_pilot.vision.solution import ScreenshotSolver, SolveOptions, coordinates  # noqa: E402
from puzzle_pilot.vision.solution.annotation import Overlay  # noqa: E402
from puzzle_pilot.vision.solution.image_io import decode_image  # noqa: E402
from recognition_metrics import normalized


def write(name, data):
    (REPORT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def reference_solutions(regions):
    """Use a permutation oracle with no engine or solver calls."""
    n = len(regions)
    for cols in itertools.permutations(range(n)):
        if any(abs(a - b) <= 1 for a, b in itertools.pairwise(cols)):
            continue
        if len({regions[r][c] for r, c in enumerate(cols)}) == n:
            yield tuple(enumerate(cols))


def assess(row, result, variant):
    recognized = result.recognition_status == "RECOGNIZED"
    verified = result.verification_status == "VERIFIED"
    expected = "regions" in row
    exact = correct = preserve = centers = False
    reference_completable = None
    if expected:
        existing = coordinates(row["queens"])
        exact = (
            recognized
            and result.size == row["size"]
            and (normalized(result.regions), result.existing_queens, result.notes)
            == (normalized(row["regions"]), existing, coordinates(row["notes"]))
        )
        if verified:
            preserve = set(existing).issubset(result.final_queens)
            correct = result.final_queens in set(reference_solutions(row["regions"]))
            if "boards" in row:
                centers = all(
                    left < p.center[0] < right and top < p.center[1] < bottom
                    for p in result.placements
                    for left, top, right, bottom in [row["boards"][0]["cells"][p.action]]
                )
        if variant == "fixture":
            reference_completable = any(
                set(existing).issubset(solution) for solution in reference_solutions(row["regions"])
            )
    return dict(
        id=row["id"],
        variant=variant,
        solver=result.solver,
        size=row.get("size"),
        state=row["state"],
        fingerprint=row.get("fingerprint"),
        theme=row.get("theme"),
        viewport=row.get("viewport"),
        dpr=row.get("dpr"),
        zoom=row.get("zoom"),
        recognized=recognized,
        exact=exact,
        incorrect_accept=recognized and not exact,
        verified=verified,
        correct=correct,
        preserved=preserve,
        centers_inside=centers,
        reference_completable=reference_completable,
        recognition_status=result.recognition_status,
        geometry_status=result.geometry_status,
        solver_status=result.solver_status,
        reason=result.failure_reason,
        model=result.model.name if result.model else None,
        seed=result.sampling_seed,
        actions=[p.action for p in result.placements],
        **{f"{key}_ms": value for key, value in result.timings_ms.items()},
    )


def distribution(values):
    return dict(median=median(values), p95=float(np.percentile(values, 95))) if values else None


def summary(rows):
    return dict(
        attempts=len(rows),
        **{
            key: sum(row[key] for row in rows)
            for key in (
                "recognized",
                "exact",
                "incorrect_accept",
                "verified",
                "correct",
                "preserved",
                "centers_inside",
            )
        },
        solver_statuses=Counter(row["solver_status"] for row in rows),
        latency_ms={
            key: distribution([row[key + "_ms"] for row in rows if row[key + "_ms"] > 0])
            for key in (
                "total",
                "decode",
                "recognition",
                "model_load",
                "solver",
                "inference",
                "search",
                "verification",
                "annotation",
            )
        },
    )


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    manifest = json.loads((REPORT / "capture_manifest.json").read_bytes())
    rows = manifest["rows"]
    positive = [r for r in rows if r["positive"]]
    assert Counter(r["size"] for r in positive) == {n: 20 for n in range(4, 9)}
    groups = Counter(r["fingerprint"] for r in positive)
    assert len(groups) == 50 and set(groups.values()) == {2}
    write(
        "protocol.json",
        dict(
            command=sys.argv,
            python=platform.python_version(),
            os=platform.platform(),
            processor=platform.processor(),
            browser=manifest["browser"],
            dependencies={
                name: version(name)
                for name in ("torch", "opencv-python", "numpy", "playwright", "fastapi")
            },
            device="cpu",
            opencv_threads=1,
            sampling_seed_schedule="930000 + positive manifest index",
            sizes=list(range(4, 9)),
            modes=list(MODES),
            profile_sha256=digest(PROFILE.read_bytes()),
            manifest_sha256=digest((REPORT / "capture_manifest.json").read_bytes()),
            timing="CPU, includes first-use actor loading and verified PNG overlays",
            stress="first three empty captures per size, JPEG 90/78 and 90%/80% resize",
        ),
    )
    gallery = REPORT / "annotated_solutions"
    gallery.mkdir(exist_ok=True)
    service = ScreenshotSolver()
    options = SolveOptions(overlay=Overlay.SOLUTION)
    before = memory()
    primary, extra, robustness, predictions = [], [], [], []
    examples = set()
    for index, row in enumerate(positive):
        payload = (CAPTURES / (row["id"] + ".png")).read_bytes()
        assert digest(payload) == row["sha256"]
        for mode in MODES:
            params = (
                replace(options, sampling_seed=930000 + index) if mode == "rl-sampled" else options
            )
            result = service.solve_image(payload, mode, params)
            predictions.append(result.to_dict())
            entry = assess(row, result, "positive")
            primary.append(entry)
            group = (row["size"], mode)
            if result.annotation_png and group not in examples:
                path = gallery / f"{row['id']}-{mode}.png"
                path.write_bytes(result.annotation_png)
                examples.add(group)
        if index % 20 == 19:
            print(f"Scored {index + 1}/100 screenshots ({len(primary)}/600 attempts)", flush=True)
        if row["state"] == "empty" and int(row["id"].split("-")[2]) < 3:
            image = decode_image(payload)
            for name, suffix, encoded in (
                ("jpeg90", ".jpg", cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]),
                ("jpeg78", ".jpg", cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])[1]),
                *(
                    (
                        f"resize{scale}",
                        ".png",
                        cv2.imencode(
                            ".png",
                            cv2.resize(
                                image,
                                None,
                                fx=scale / 100,
                                fy=scale / 100,
                                interpolation=cv2.INTER_AREA,
                            ),
                        )[1],
                    )
                    for scale in (90, 80)
                ),
            ):
                variant = encoded.tobytes()
                (CAPTURES / (row["id"] + "-" + name + suffix)).write_bytes(variant)
                altered = dict(row)
                altered.pop("boards")
                result = service.solve_image(variant)
                robustness.append(assess(altered, result, name))
    for row in rows:
        if row["positive"]:
            continue
        payload = (CAPTURES / (row["id"] + ".png")).read_bytes()
        assert digest(payload) == row["sha256"]
        modes = MODES if row["state"] == "unsolvable" else ("classical",)
        for mode in modes:
            result = service.solve_image(
                payload, mode, replace(options, overlay=Overlay.RECOGNITION)
            )
            extra.append(assess(row, result, "fixture"))
            if result.annotation_png and mode == "classical":
                (gallery / (row["id"] + "-recognition.png")).write_bytes(result.annotation_png)

    after = memory()
    combined = primary + extra + robustness
    write("benchmark.json", dict(primary=primary, fixtures=extra, robustness=robustness))
    write("predictions.json", predictions)
    with (REPORT / "per_image_results.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in combined for k in r))
        )
        writer.writeheader()
        writer.writerows(combined)

    result = dict(
        unique_layouts=len(groups),
        positive_screenshots=len(positive),
        paired_attempts=len(primary),
        positive_recognition=summary([r for r in primary if r["solver"] == "classical"]),
        by_solver={mode: summary([r for r in primary if r["solver"] == mode]) for mode in MODES},
        by_size={n: summary([r for r in primary if r["size"] == n]) for n in range(4, 9)},
        robustness={
            v: summary([r for r in robustness if r["variant"] == v])
            for v in ("jpeg90", "jpeg78", "resize90", "resize80")
        },
        fixtures={
            state: summary([r for r in extra if r["state"] == state])
            for state in sorted({r["state"] for r in extra})
        },
        process_memory_mib=dict(start=before, end=after),
        examples=len(examples),
    )
    write("summary.json", result)
    write(
        "failure_analysis.json",
        dict(
            positive=[r for r in primary if not r["verified"] or r["incorrect_accept"]],
            robustness=[r for r in robustness if not r["exact"]],
            fixtures=extra,
        ),
    )


if __name__ == "__main__":
    main()

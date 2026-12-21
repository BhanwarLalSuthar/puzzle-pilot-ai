"""Score saved MV3 observations and CPU ORT against immutable PyTorch references."""

import csv
import io
import json
import os
import platform
import zipfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from browser_fixtures import REPEATS, WARMUPS, reference
from export_browser_models import (
    EXPORTS,
    LOGIT_LIMIT,
    OUT,
    PROB_LIMIT,
    ROOT,
    cpu_session,
    identity,
    sha256_file,
    write_json,
)

EXT = ROOT / "extension/dist"


def read(path: Path) -> dict | list:
    return json.loads(path.read_bytes())


def bundle(build: dict) -> dict:
    paths = sorted(p for p in EXT.rglob("*") if p.is_file())
    if build != {p.relative_to(EXT).as_posix(): sha256_file(p) for p in paths}:
        raise ValueError("The measured build differs from extension/dist")
    buffer = io.BytesIO()
    sizes = {}
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for p in paths:
            key = p.relative_to(EXT).as_posix()
            archive.write(p, key)
            sizes[key] = p.stat().st_size
    return dict(files=sizes, total_bytes=sum(sizes.values()), zip_bytes=buffer.tell())


def compare(row: dict, name: str, runtime: str, result: dict) -> dict:
    expected = row["outputs"][name]
    mask = np.array(row["mask"], bool)
    scores = np.asarray(result["logits"])
    probabilities = np.asarray(result["probabilities"])
    if scores.shape != mask.shape or probabilities.shape != mask.shape:
        raise ValueError("Wrong output shape")
    if not np.isfinite(scores).all() or not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite output")
    logits = np.abs(scores - expected["logits"])
    probs = np.abs(probabilities - expected["probabilities"])
    top = expected["top"]
    margin = expected["logits"][top[0]] - expected["logits"][top[1]] if len(top) > 1 else None
    pick = result["greedy"]
    if runtime == "chrome":
        if result["action"] != pick or result["selectedProbability"] != (
            probabilities[pick] if pick >= 0 else 0
        ):
            raise ValueError(f"Inconsistent reported selection for {name} on {row['puzzle']}")
    live = bool(mask.any())
    legal = bool(0 <= pick < len(mask) and mask[pick]) if live else pick == -1
    good_mass = abs(float(probabilities.sum()) - int(live)) <= PROB_LIMIT and bool(
        (probabilities >= 0).all()
    )
    return dict(
        actor=name,
        runtime=runtime,
        size=row["size"],
        puzzle=row["puzzle"],
        kind=row["kind"],
        status=row["status"],
        legal_actions=int(mask.sum()),
        features_equal=result["features"] == row["features"],
        mask_equal=result["mask"] == row["mask"],
        status_equal=result["status"] == row["status"],
        cells=len(mask),
        max_logit=float(logits.max()),
        mean_logit=float(logits.mean()),
        max_prob=float(probs.max()),
        mean_prob=float(probs.mean()),
        entropy_error=abs(expected["entropy"] - result["entropy"]),
        illegal_mass=float(probabilities[~mask].sum()),
        valid_mass=good_mass,
        legal=legal,
        reference_action=expected["greedy"],
        action=pick,
        greedy_equal=pick == expected["greedy"],
        reference_top=top,
        top=result["top"],
        top_equal=top == result["top"],
        margin=margin,
        near_tie=margin is not None and margin <= 2 * LOGIT_LIMIT,
    )


def summarize(rows: list[dict]) -> dict:
    count = len(rows)
    cells = sum(r["cells"] for r in rows)
    fields = [
        "features_equal",
        "mask_equal",
        "status_equal",
        "greedy_equal",
        "top_equal",
        "legal",
        "valid_mass",
    ]
    totals = {key: sum(r[key] for r in rows) for key in fields}
    maximum = {
        key: max(r[key] for r in rows)
        for key in ("max_logit", "max_prob", "illegal_mass", "entropy_error")
    }
    means = {
        key: sum(r[key] * r["cells"] for r in rows) / cells for key in ("mean_logit", "mean_prob")
    }
    passed = (
        all(totals[k] == count for k in fields if k != "top_equal")
        and maximum["illegal_mass"] == 0
        and maximum["max_logit"] <= LOGIT_LIMIT
        and maximum["max_prob"] <= PROB_LIMIT
    )
    return dict(
        states=count,
        cells=cells,
        **totals,
        **maximum,
        **means,
        passed=passed,
        minimum_margin=min(r["margin"] for r in rows if r["margin"] is not None),
        near_ties=sum(r["near_tie"] for r in rows),
        terminal=sum(r["legal_actions"] == 0 for r in rows),
        exceptions=[
            r
            for r in rows
            if not all(r[k] for k in fields)
            or r["max_logit"] > LOGIT_LIMIT
            or r["max_prob"] > PROB_LIMIT
            or r["illegal_mass"]
        ],
    )


def score(fixtures: list, chrome: dict, manifest: dict) -> dict:
    summary = {}
    records = []
    for name in EXPORTS:
        model = manifest["models"][name]
        path = EXT / "models" / f"{name}.onnx"
        if identity(name)[1] != model["source"] or sha256_file(path) != model["sha256"]:
            raise ValueError("Frozen model identity mismatch")
        session = cpu_session(path)
        group = {"chrome": [], "python_ort": []}
        for row, browser in zip(fixtures, chrome["predictions"][name], strict=True):
            n = row["size"]
            features = np.array(row["features"], np.float32).reshape(1, 10, n, n)
            raw = session.run(["logits"], {"features": features})[0]
            ort = reference(torch.from_numpy(raw), torch.tensor([row["mask"]], dtype=torch.bool))
            # Python ORT reuses reference preprocessing and masking.
            for key in ("features", "mask", "status"):
                ort[key] = row[key]
            group["python_ort"].append(compare(row, name, "python_ort", ort))
            group["chrome"].append(compare(row, name, "chrome", browser))
        for runtime, rows in group.items():
            summary[f"{name}/{runtime}"] = summarize(rows)
            records.extend(rows)
    with (OUT / "per_state_comparison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return summary


def timing(case: dict) -> dict:
    def stats(values):
        return dict(
            mean=float(np.mean(values)),
            median=float(np.median(values)),
            p95=float(np.percentile(values, 95)),
        )

    samples = case["samples"]
    stages = case["stages"]
    assert len(samples) == len(stages) == REPEATS
    data = {key: stats([row[key] for row in samples]) for key in samples[0]}
    data.update({key: stats([row[key] for row in stages]) for key in stages[0]})
    if "load" in case:
        data.update(
            cold=case["load"]["loadMs"],
            asset=case["load"]["assetMs"],
            wasm_instantiate=case["wasm"]["ms"],
            first=case["first"]["timing"]["forward"],
        )
    else:
        data.update(first=case["first"]["forward"])
    return data


def main() -> None:
    torch.set_num_threads(1)
    chrome = read(OUT / "chrome.json")
    cpu = read(OUT / "cpu.json")
    offline = read(OUT / "offline_verification.json")
    manifest = read(OUT / "export_manifest.json")
    digest = sha256_file(OUT / "fixtures.json")
    assert digest == chrome["fixtures_sha256"] == cpu["fixtures_sha256"]
    fixtures = read(OUT / "fixtures.json")
    coverage = Counter(row["size"] for row in fixtures if row["kind"] == "empty" and row["ordinal"])
    if coverage != {n: 20 for n in range(4, 9)} or len(fixtures) != 710:
        raise ValueError("Incomplete fixture inventory")
    sizes = bundle(chrome["build"])
    write_json(OUT / "bundle_sizes.json", sizes)
    results = score(fixtures, chrome, manifest)
    traces = chrome["traces"]
    parity = dict(
        fixtures_sha256=digest,
        development_layouts_by_size=coverage,
        states=len(fixtures),
        layouts=len({r["puzzle"] for r in fixtures if r["ordinal"]}),
        status=Counter(r["status"] for r in fixtures),
        single=sum(sum(r["mask"]) == 1 for r in fixtures),
        thresholds=dict(logits=LOGIT_LIMIT, probabilities=PROB_LIMIT),
        results=results,
        rollouts=traces,
        rollouts_equal=traces == cpu["traces"],
    )
    write_json(OUT / "parity_results.json", parity)
    perf = dict(
        command="python scripts/verify_browser_models.py",
        platform=platform.platform(),
        cpu=platform.processor(),
        logical_cores=os.cpu_count(),
        threads=1,
        batch=1,
        units="ms",
        warmups=WARMUPS,
        repeats=REPEATS,
        memory=chrome["memory"],
        runtime=read(ROOT / "extension/package.json")["dependencies"]["onnxruntime-web"],
        chrome_version=offline["chrome"],
        playwright=version("playwright"),
        chrome={key: timing(case) for key, case in chrome["timings"].items()},
        torch={key: timing(case) for key, case in cpu["timings"].items()},
    )
    write_json(OUT / "performance.json", perf)
    for k, v in results.items():
        print(k, {key: x for key, x in v.items() if key != "exceptions"})
    print(parity["status"], parity["single"], "traces equal", parity["rollouts_equal"])
    print("Build", sizes["total_bytes"], sizes["zip_bytes"])
    for key, t in perf["chrome"].items():
        print(
            key,
            *[round(t[k], 2) for k in ("cold", "wasm_instantiate", "first")],
            round(t["forward"]["median"], 3),
            round(t["forward"]["p95"], 3),
            round(t["decision"]["median"], 3),
            round(perf["torch"][key]["forward"]["median"], 3),
        )
    print("Memory", chrome["memory"])
    if not (
        parity["rollouts_equal"]
        and len(traces) == 20
        and parity["layouts"] == 100
        and len(perf["chrome"]) == len(perf["torch"]) == offline["cold_pages"] == 10
        and offline["offline"]
        and offline["dispose_and_reload"]
        and set(offline["reopened"]) == set(EXPORTS)
        and all(row["passed"] for row in results.values())
        and all(t["forward"]["median"] < 50 for t in perf["chrome"].values())
        and not offline["unexpected"]
        and not offline["errors"]
    ):
        raise SystemExit("Review the recorded feasibility failures")


if __name__ == "__main__":
    main()

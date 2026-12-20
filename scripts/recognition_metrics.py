"""Oriented, whole-state scoring after prediction. No inference imports."""

from collections import Counter

from evaluate_board_detection import FIELDS, distribution, rate

CLASSES = ("EMPTY", "QUEEN", "NOTE")
EXACT = ("regions", "queens", "notes", "complete")


def normalized(matrix) -> tuple:
    """First occurrence order only. Never rotate or reflect."""
    mapping = {}
    return tuple(tuple(mapping.setdefault(v, len(mapping)) for v in row) for row in matrix)


def score(row: dict, pred: dict, ms: float) -> dict:
    accepted = pred["status"] == "RECOGNIZED"
    geometry = pred["geometry"]
    result = {k: row[k] for k in ("id", "positive", "fingerprint", *FIELDS)}
    result.update(
        ms=ms,
        accepted=accepted,
        status=pred["status"],
        reason=pred["reason"],
        localized=geometry["status"] == "DETECTED",
        predicted_size=geometry["size"],
        uncertain_cells=pred["uncertain_cells"],
        uncertain_boundaries=pred["uncertain_boundaries"],
    )
    if not row["positive"]:
        return dict(result, outcome="false_accept" if accepted else "true_reject")
    n = row["size"]
    aligned = accepted and n == geometry["size"]
    result.update(
        regions=aligned and normalized(row["regions"]) == normalized(pred["regions"]),
        queens=aligned and row["queens"] == pred["queens"],
        notes=aligned and row["notes"] == pred["notes"],
    )
    complete = all(result[k] for k in EXACT[:-1])
    counts = Counter()
    cuts = Counter()
    for a in range(n * n):
        r, c = divmod(a, n)
        truth = "QUEEN" if row["queens"][r][c] else "NOTE" if row["notes"][r][c] else "EMPTY"
        guess = pred["symbols"][a]["symbol"] if aligned else "MISSING"
        counts[truth + "/" + guess] += 1
        for dr, dc in ((0, 1), (1, 0)):
            if r + dr >= n or c + dc >= n:
                continue

            def cut(matrix, r=r, c=c, dr=dr, dc=dc):
                return matrix[r][c] != matrix[r + dr][c + dc]

            actual = cut(row["regions"])
            found = aligned and cut(pred["regions"])
            cuts["tp" if actual and found else "fn" if actual else "fp" if found else "tn"] += 1
    return dict(
        result,
        complete=complete,
        cells=counts,
        cuts=cuts,
        outcome="correct" if complete else "incorrect" if accepted else "rejected",
    )


def binary(tp: int, fp: int, fn: int) -> dict:
    return dict(
        precision=rate(tp, tp + fp), recall=rate(tp, tp + fn), f1=rate(2 * tp, 2 * tp + fp + fn)
    )


def accuracy(rows: list[dict]) -> dict:
    cells = Counter()
    cuts = Counter()
    for row in rows:
        cells.update(row["cells"])
        cuts.update(row["cuts"])
    matrix = {a: {b: cells[a + "/" + b] for b in (*CLASSES, "MISSING")} for a in CLASSES}

    def classification(label: str):
        tp = matrix[label][label]
        return binary(
            tp, sum(row[label] for row in matrix.values()) - tp, sum(matrix[label].values()) - tp
        )

    return dict(
        exact={k: rate(sum(r[k] for r in rows), len(rows)) for k in EXACT},
        boundaries=binary(cuts["tp"], cuts["fp"], cuts["fn"]),
        queen=classification("QUEEN"),
        note=classification("NOTE"),
        empty=classification("EMPTY")["recall"],
        confusion=matrix,
    )


def summarize(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["positive"]]
    accepted = [r for r in pos if r["accepted"]]
    counts = Counter(r["outcome"] for r in rows)
    return dict(
        images=len(rows),
        positives=len(pos),
        localization_acceptance=rate(sum(r["localized"] for r in pos), len(pos)),
        correct=rate(counts["correct"], len(pos)),
        incorrect=rate(counts["incorrect"], len(pos)),
        rejected=rate(counts["rejected"], len(pos)),
        false_accepts=rate(counts["false_accept"], len(rows) - len(pos)),
        unconditional=accuracy(pos),
        conditional=accuracy(accepted),
        latency_ms=distribution([r["ms"] for r in rows]),
        positive_ms=distribution([r["ms"] for r in pos]),
        statuses=Counter(r["status"] for r in rows),
    )


def breakdown(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]

    def groups(subset, field):
        return {
            v: summarize([r for r in subset if str(r[field]) == v])
            for v in sorted({str(r[field]) for r in subset})
        }

    return dict(
        overall=summarize(rows),
        by={k: groups(pos, k) for k in FIELDS},
        negatives=groups(neg, "state"),
    )

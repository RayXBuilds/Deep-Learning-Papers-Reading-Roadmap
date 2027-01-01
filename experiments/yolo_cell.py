"""Enumerate top classes before thresholding and NMS for one YOLO v1 cell."""
import hashlib
import json
from itertools import product
from pathlib import Path

# Dyadic values keep products exactly representable in binary.
CONFIDENCES = (0.25, 0.5, 1.0)
VECTORS = ((0.75, 0.25), (0.25, 0.75))


def scores(confidences, vectors, shared):
    if len(vectors) != (1 if shared else len(confidences)):
        raise ValueError("Expected one class vector per cell or one per box")
    return [[c * p for p in vectors[0 if shared else i]]
            for i, c in enumerate(confidences)]


def winner(pair):
    a, b = pair
    if a == b:
        return "="
    return "A" if a > b else "B"


def enumerate_cell(boxes, shared):
    counts = {}
    for confidence in product(CONFIDENCES, repeat=boxes):
        for vectors in product(VECTORS, repeat=1 if shared else boxes):
            rows = scores(confidence, vectors, shared)
            pattern = "".join(winner(row) for row in rows)
            counts[pattern] = counts.get(pattern, 0) + 1
    return counts


def measure():
    cases = []
    for boxes in (2, 3):
        cases.append({"boxes": boxes, "voc_outputs": 7 * 7 * (5 * boxes + 20),
                      "shared": enumerate_cell(boxes, True),
                      "independent": enumerate_cell(boxes, False)})
    passed = all(
        case["shared"] == {label * n: 3**n for label in "AB"}
        and case["independent"] == {"".join(seq): 3**n for seq in product("AB", repeat=n)}
        for case, n in zip(cases, (2, 3), strict=True))
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "confidences": list(CONFIDENCES), "vectors": list(map(list, VECTORS)),
            "cases": cases, "passed": passed}


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

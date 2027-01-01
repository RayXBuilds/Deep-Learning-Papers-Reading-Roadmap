"""Exhaustive spatial permutations of a fixed feature map, Gatys et al. (2015)."""
import hashlib
import json
from itertools import permutations
from pathlib import Path


REFERENCE = [[1, 2, 3, 4], [4, 3, 2, 1]]


def gram(features):
    return [[sum(x * y for x, y in zip(a, b, strict=True)) for b in features]
            for a in features]


def distance_squared(a, b):
    return sum((x - y) ** 2 for row, other in zip(a, b, strict=True)
               for x, y in zip(row, other, strict=True))


def losses(features, reference):
    channels, positions = len(features), len(features[0])
    content = distance_squared(features, reference) / 2
    style = distance_squared(gram(features), gram(reference)) / (4 * channels**2 * positions**2)
    return content, style


def sweep(reference, joint):
    rows = []
    for order in permutations(range(len(reference[0]))):
        moved = [[x[k] for k in order] for x in reference]
        if not joint:
            moved[0] = reference[0]
        content, style = losses(moved, reference)
        rows.append({"order": list(order), "content": content, "style": style,
                     "cross_term": gram(moved)[0][1]})
    return rows


def measure():
    shared = sweep(REFERENCE, True)
    single = sweep(REFERENCE, False)
    summary = {}
    for name, rows in (("shared", shared), ("second_only", single)):
        summary[name] = {
            "count": len(rows),
            "zero_style": sum(row["style"] == 0 for row in rows),
            "zero_content": sum(row["content"] == 0 for row in rows),
            "max_content": max(row["content"] for row in rows),
            "max_style": max(row["style"] for row in rows),
        }
    passed = (gram(REFERENCE) == [[30, 20], [20, 30]]
              and summary["shared"] == dict(count=24, zero_style=24, zero_content=1,
                                            max_content=20, max_style=0)
              and summary["second_only"] == dict(count=24, zero_style=1, zero_content=1,
                                                 max_content=10, max_style=25/32))
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "reference": REFERENCE, "gram": gram(REFERENCE),
            "shared": shared, "second_only": single, "summary": summary, "passed": passed}


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["passed"] else 1)

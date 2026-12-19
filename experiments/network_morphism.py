"""Probe two factorizations of the same tanh layer, without training."""
import hashlib
import json
from math import tanh
from pathlib import Path


G = [[3, -1], [1, 3]]
A = [[1, 1], [1, -1]]
B = [[1, 2], [2, -1]]


def matvec(matrix, x):
    return [sum(w * t for w, t in zip(row, x, strict=True)) for row in matrix]


def activate(x, a):
    if not 0 <= a <= 1:
        raise ValueError("a must lie in [0, 1]")
    return [a * t + (1 - a) * tanh(t) for t in x]


def parent(x):
    return [tanh(t) for t in matvec(G, x)]


def child(x, a, scale):
    hidden = [scale * t for t in matvec(A, x)]
    return [tanh(t / scale) for t in matvec(B, activate(hidden, a))]


def distance(u, v):
    return max(abs(x - y) for x, y in zip(u, v, strict=True))


def measure():
    grid = [-1, -0.5, 0, 0.5, 1]
    probes = [(x, y) for x in grid for y in grid]
    tol = 1e-12
    rows = []
    passed = True
    for a in [1, 0.5, 0]:
        first = [child(x, a, 1) for x in probes]
        second = [child(x, a, 2) for x in probes]
        errors = [
            max(distance(parent(x), y) for x, y in zip(probes, outputs, strict=True))
            for outputs in (first, second)
        ]
        gap = max(distance(u, v) for u, v in zip(first, second, strict=True))
        passed &= (max(*errors, gap) <= tol if a == 1 else min(*errors, gap) > tol)
        rows.append({"a": a, "max_error_by_scale": [round(e, 10) for e in errors],
                     "max_child_gap": round(gap, 10)})
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None, "G": G, "A": A, "B": B, "scales": [1, 2],
        "grid_per_axis": grid, "probe_count": len(probes),
        "tolerance": tol, "reported_decimals": 10, "results": rows, "passed": passed,
    }


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

"""Can an exact policy match hide information loss in frozen features?"""
import hashlib
import json
from itertools import product
from math import exp
from pathlib import Path


def policy(q):
    weights = [exp(v - max(q)) for v in q]
    return [w / sum(weights) for w in weights]


def encode(point, mode):
    x, y = point
    if mode == "x_only":
        return [x, x**2]
    if mode == "mixed":
        return [x + y, x - y]
    raise ValueError(mode)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def fit(rows, labels):
    """Least squares without an intercept, for two independent columns."""
    u, v = zip(*rows, strict=True)
    a, d = dot(u, u), dot(u, labels)
    b, c, e = dot(u, v), dot(v, v), dot(v, labels)
    det = a * c - b * b
    if not det:
        raise ValueError("Dependent features")
    return [(c * d - b * e) / det, (a * e - b * d) / det]


def evaluate(mode, train, test):
    rows = [encode(point, mode) for point in train]
    decoder = [fit(rows, column) for column in zip(*train, strict=True)]
    head = [1, 0] if mode == "x_only" else [0.5, 0.5]
    errors = []
    for x, y in train + test:
        teacher = policy([x + y, -x + y])
        z = dot(head, encode((x, y), mode))
        student = policy([z, -z])
        errors.extend(abs(a - b) for a, b in zip(teacher, student, strict=True))
    predictions = [[dot(w, encode(point, mode)) for w in decoder] for point in test]
    pairs = list(zip(test, predictions, strict=True))
    mse = sum((x - u)**2 + (y - v)**2 for (x, y), (u, v) in pairs) / len(pairs)
    accuracy = [sum((point[i] >= 0) == (pred[i] >= 0) for point, pred in pairs) / len(pairs)
                for i in (0, 1)]
    return {"policy_head": head, "policy_max_abs_error": max(errors), "decoder": decoder,
            "test_predictions": predictions, "mean_squared_distance": mse,
            "sign_accuracy_xy": accuracy}


def measure():
    train = [list(p) for p in product((-1, 1), (-1, 1))]
    test = [list(p) for p in product((-2, 2), (-1, 1))]
    tol = 1e-12
    cases = {mode: evaluate(mode, train, test) for mode in ("x_only", "mixed")}
    x_only, mixed = cases["x_only"], cases["mixed"]
    passed = (all(row["policy_max_abs_error"] <= tol for row in cases.values())
              and abs(x_only["mean_squared_distance"] - 1) <= tol
              and mixed["mean_squared_distance"] <= tol
              and x_only["sign_accuracy_xy"] == [1, 0.5]
              and mixed["sign_accuracy_xy"] == [1, 1])
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "temperature": 1, "train": train, "test": test,
            "cases": cases, "tolerance": tol, "passed": passed}


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

"""Check the gradient of a fixed sparse weight-sharing map."""
import hashlib
import json
from math import isclose
from pathlib import Path


def predict(inputs, indices, centers):
    return sum(x * centers[k] for x, k in zip(inputs, indices, strict=True) if k is not None)


def loss(inputs, indices, centers, target):
    return 0.5 * (predict(inputs, indices, centers) - target)**2


def gradients(inputs, indices, centers, target):
    residual = predict(inputs, indices, centers) - target
    groups = [[] for _ in centers]
    for x, k in zip(inputs, indices, strict=True):
        if k is not None:
            groups[k].append(x * residual)
    return groups


def central_difference(inputs, indices, centers, target, h):
    values = []
    for k in range(len(centers)):
        plus, minus = centers.copy(), centers.copy()
        plus[k] += h
        minus[k] -= h
        values.append((loss(inputs, indices, plus, target) - loss(inputs, indices, minus, target))
                      / (2 * h))
    return values


def measure():
    indices = [0, 0, None, 0, 1]
    centers = [1.0, -2.0]
    target, rate, h, tol = 0, 1 / 8, 2**-12, 1e-10
    cases = {}
    for name, inputs in [("unequal_counts", [2, -1, 100, 2, 1]),
                         ("cancellation", [2, -1, 100, -1, 1])]:
        groups = gradients(inputs, indices, centers, target)
        summed = [sum(group) for group in groups]
        averaged = [sum(group) / len(group) for group in groups]
        numerical = central_difference(inputs, indices, centers, target, h)
        row = {"inputs": inputs, "contributions": groups, "central_difference": numerical,
               "initial_loss": loss(inputs, indices, centers, target)}
        for rule, grad in [("sum", summed), ("mean", averaged)]:
            updated = [c - rate * g for c, g in zip(centers, grad, strict=True)]
            row[rule] = {
                "gradient": grad,
                "max_abs_error": max(abs(g - n) for g, n in zip(grad, numerical, strict=True)),
                "updated": updated, "loss": loss(inputs, indices, updated, target),
            }
        cases[name] = row
    cancel = cases["cancellation"]
    passed = (all(row["sum"]["max_abs_error"] <= tol for row in cases.values())
              and cases["unequal_counts"]["mean"]["max_abs_error"] > tol
              and all(g != 0 for g in cancel["contributions"][0])
              and isclose(cancel["sum"]["updated"][0], centers[0], rel_tol=0, abs_tol=tol))
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None, "indices": indices, "centers": centers, "target": target,
        "learning_rate": rate, "difference_step": h, "tolerance": tol,
        "cases": cases, "passed": passed,
    }


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

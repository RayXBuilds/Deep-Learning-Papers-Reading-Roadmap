"""Fit a linear new column with and without access to a frozen feature."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


INPUTS = list(product((-1, 1), repeat=2))


def old_column(x):
    return x[0]


def fit(target, lateral):
    # The new column sees x2 directly. Its optional lateral input is the old activation.
    features = [(x[1], old_column(x)) if lateral else (x[1],) for x in INPUTS]
    labels = [target(*x) for x in INPUTS]
    old_before = [old_column(x) for x in INPUTS]
    weights = [0.0] * len(features[0])
    losses = []
    for step in range(2):
        errors = [sum(w * h for w, h in zip(weights, row)) - y
                  for row, y in zip(features, labels)]
        losses.append(sum(e * e for e in errors) / len(errors))
        if step == 0:
            # Unit learning rate, gradient of half the mean squared error.
            for j in range(len(weights)):
                weights[j] -= sum(e * row[j] for e, row in zip(errors, features)) / len(errors)
    return {"lateral": lateral, "weights": weights, "new_mse": losses,
            "old_max_drift": max(abs(old_column(x) - before)
                                 for x, before in zip(INPUTS, old_before))}


def measure():
    tasks = {"add": lambda a, b: b + a, "interaction": lambda a, b: b + a * b}
    return {"inputs": INPUTS, "runs": {name: [fit(target, lateral) for lateral in (False, True)]
            for name, target in tasks.items()},
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

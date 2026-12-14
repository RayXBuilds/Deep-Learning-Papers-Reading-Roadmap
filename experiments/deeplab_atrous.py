"""Compare dense dilated filtering with filtering separate sampling phases."""
import hashlib
import json
from pathlib import Path


def filter_signal(signal, weights, rate):
    width = 1 + (len(weights) - 1) * rate
    return [
        sum(weight * signal[start + k * rate] for k, weight in enumerate(weights))
        for start in range(len(signal) - width + 1)
    ]


def measure():
    signal = [2, 0, 3, 1, 4, 4, 2, 5, 1]
    changed = signal.copy()
    changed[3] += 5
    weights = [1, -2, 1]
    cases = {}
    for name, values in (("original", signal), ("perturbed", changed)):
        cases[name] = {
            "input": values,
            "even_only": filter_signal(values[::2], weights, 1),
            "odd_only": filter_signal(values[1::2], weights, 1),
            "dense": filter_signal(values, weights, 2),
        }
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None,
        "weights": weights,
        "rate": 2,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

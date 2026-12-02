"""Trace repeated erase/add writes with a fixed two-slot address."""
from hashlib import sha256
import json
from pathlib import Path


def write(memory, weights, erase, add):
    return [[old * (1 - weight * gate) + weight * value
             for old, gate, value in zip(row, erase, add, strict=True)]
            for row, weight in zip(memory, weights, strict=True)]


def measure():
    initial = [[0.0, 2.0], [0.0, -3.0]]
    erase, add = [1.0, 0.0], [1.0, 0.0]
    runs = []
    for weights in ([1.0, 0.0], [0.875, 0.125]):
        memory = initial
        for step in range(1, 17):
            memory = write(memory, weights, erase, add)
            if step in (1, 4, 16):
                runs.append({"weights": weights, "writes": step, "memory": memory,
                             "target_error": abs(1 - memory[0][0]),
                             "neighbor_drift": abs(memory[1][0] - initial[1][0])})
    return {"initial": initial, "erase": erase, "add": add, "runs": runs,
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

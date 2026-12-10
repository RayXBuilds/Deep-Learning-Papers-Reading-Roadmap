"""Measure target drift for identical transitions and periodic hard copies."""
import hashlib
import json
from pathlib import Path


def trajectory(period, terminal=False):
    q = 0.0
    targets = []
    values = []
    for step in range(6):
        if step % period == 0:
            snapshot = q
        target = 1.0 if terminal else 1.0 + 0.5 * snapshot
        q += 0.5 * (target - q)
        targets.append(target)
        values.append(q)
    return {"targets": targets, "values": values,
            "target_changes": sum(a != b for a, b in zip(targets, targets[1:]))}


def measure():
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "reward": 1, "discount": 0.5, "step_size": 0.5,
            "period_1": trajectory(1), "period_3": trajectory(3),
            "terminal_3": trajectory(3, terminal=True)}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

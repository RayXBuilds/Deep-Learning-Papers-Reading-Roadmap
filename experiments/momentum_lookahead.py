"""Compare classical and Nesterov momentum along quadratic directions."""
import hashlib
import json
from pathlib import Path


def trajectory(curvature, *, lookahead, momentum, learning_rate, steps):
    position = 1.0
    velocity = 0.0
    positions = [position]
    for _ in range(steps):
        carry = momentum * velocity
        probe = position + carry if lookahead else position
        velocity = carry - learning_rate * curvature * probe
        position += velocity
        positions.append(position)
    return positions


def measure():
    settings = {"momentum": 0.75, "learning_rate": 0.125, "steps": 8}
    cases = []
    for curvature in (1, 8, 12):
        cases.append({
            "curvature": curvature,
            "classical": trajectory(curvature, lookahead=False, **settings),
            "nesterov": trajectory(curvature, lookahead=True, **settings),
        })
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None,
        "initial_position": 1,
        "initial_velocity": 0,
        **settings,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

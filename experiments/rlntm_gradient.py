"""Enumerate a two-step tape controller and compare REINFORCE baselines."""
import hashlib
import json
from itertools import product
from pathlib import Path


def trajectories(p):
    if not 0 < p < 1:
        raise ValueError("Both actions need positive probability")
    for a, b in product((0, 1), repeat=2):
        weight = (p if a else 1 - p) * (p if b else 1 - p)
        positions = [a, a + b]
        first, last = int(positions[0] == 1), int(positions[1] == 2)
        total = first + last
        score1, score2 = a - p, b - p
        centered_first = score1 * (total - (p + p**2))
        yield {
            "moves": [a, b], "probability": weight, "positions": positions,
            "rewards": [first, last],
            "estimates": {
                "full": (score1 + score2) * total,
                "future": score1 * total + score2 * last,
                "history": centered_first + score2 * (last - a * p),
                "leaked": centered_first + score2 * (last - last),
            },
        }


def moments(rows, name):
    values = [(row["probability"], row["estimates"][name]) for row in rows]
    mean = sum(prob * value for prob, value in values)
    variance = sum(prob * (value - mean)**2 for prob, value in values)
    return {"mean": mean, "variance": variance}


def measure():
    p, tol = 0.5, 1e-12
    rows = list(trajectories(p))
    grad = p * (1 - p) * (1 + 2 * p)
    stats = {name: moments(rows, name) for name in rows[0]["estimates"]}
    passed = (
        abs(sum(row["probability"] for row in rows) - 1) <= tol
        and all(abs(stats[k]["mean"] - grad) <= tol for k in ("full", "future", "history"))
        and stats["full"]["variance"] > stats["future"]["variance"]
        > stats["history"]["variance"] > stats["leaked"]["variance"]
        and abs(stats["leaked"]["mean"] - grad) > tol
    )
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None, "advance_probability": p, "logit_gradient": grad,
        "trajectories": rows, "moments": stats, "tolerance": tol, "passed": passed,
    }


if __name__ == "__main__":
    result = measure()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

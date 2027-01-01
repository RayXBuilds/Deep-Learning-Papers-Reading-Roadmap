"""Test how a critic's action slope affects a one-step deterministic actor."""
import hashlib
import json
from pathlib import Path


def reward(action):
    return -(action - 0.5)**2


def critic(action, k):
    return reward(action) + k * action * (action**2 - 1)


def slope(action, k):
    return 1 - 2 * action + k * (3 * action**2 - 1)


def step(k, replay):
    mse = sum((critic(a, k) - reward(a))**2 for a in replay) / len(replay)
    gradient = slope(0, k)
    action = 0.25 * gradient
    return {"k": k, "replay_mse": mse, "gradient": gradient,
            "next_action": action, "critic_gain": critic(action, k) - critic(0, k),
            "reward_gain": reward(action) - reward(0)}


def measure():
    replay = [-1, 0, 1]
    rows = [step(k, replay) for k in (0, 1, 2)]
    extra = step(2, replay + [0.5])
    passed = (all(r["replay_mse"] == 0 for r in rows)
              and [r["gradient"] for r in rows] == [1, 0, -1]
              and [r["reward_gain"] for r in rows] == [3/16, 0, -5/16]
              and rows[-1]["critic_gain"] == 5/32 and extra["replay_mse"] == 9/64)
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "replay": replay, "initial_action": 0, "learning_rate": 0.25,
            "rows": rows, "extra_action": 0.5, "augmented": extra, "passed": passed}


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

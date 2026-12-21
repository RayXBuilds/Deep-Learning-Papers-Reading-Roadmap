"""A3C local targets for a rollout boundary and a true terminal state."""
import hashlib
import json
from pathlib import Path


def targets(rewards, gamma, end_value, *, terminal):
    if not 0 <= gamma <= 1 or not rewards:
        raise ValueError("Expected a nonempty rollout and a discount in [0, 1]")
    result = []
    carry = 0.0 if terminal else end_value
    for reward in reversed(rewards):
        carry = reward + gamma * carry
        result.append(carry)
    return result[::-1]


def actor_terms(returns, values, probabilities):
    # Binary policy, sampled action 1. Treat advantages as fixed weights.
    advantages = [r - v for r, v in zip(returns, values, strict=True)]
    gradients = [(1 - p) * a for p, a in zip(probabilities, advantages, strict=True)]
    return {"targets": returns, "advantages": advantages, "logit_gradients": gradients}


def measure():
    rewards = [0, 1, 0]
    values = [0.875, 1.25, 1.0]
    probabilities = [0.5] * len(rewards)
    gamma, end_value, tol = 0.5, 4.0, 1e-12
    cases = {}
    for name, terminal in [("rollout_limit", False), ("terminal", True)]:
        returns = targets(rewards, gamma, end_value, terminal=terminal)
        cases[name] = actor_terms(returns, values, probabilities)
    next_values = values[1:] + [end_value]
    one_step = [r + gamma * v for r, v in zip(rewards, next_values, strict=True)]
    cases["one_step"] = actor_terms(one_step, values, probabilities)
    full, stopped = cases["rollout_limit"], cases["terminal"]
    gaps = [a - b for a, b in zip(full["targets"], stopped["targets"], strict=True)]
    error = max(abs(gap - end_value * gamma ** (len(rewards) - i))
                for i, gap in enumerate(gaps))
    flips = sum(a * b < 0 for a, b in zip(full["logit_gradients"],
                                         stopped["logit_gradients"], strict=True))
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None, "gamma": gamma, "rewards": rewards, "values": values,
        "end_value_if_continuing": end_value, "prob_action_one": probabilities,
        "sampled_actions": [1] * len(rewards), "entropy_weight": 0,
        "cases": cases, "target_gaps": gaps, "max_gap_error": error,
        "sign_flips": flips, "tolerance": tol,
        "passed": (error <= tol and flips == 3
                   and cases["one_step"]["logit_gradients"][0] < 0
                   and full["logit_gradients"][0] > 0),
    }


if __name__ == "__main__":
    result = measure()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

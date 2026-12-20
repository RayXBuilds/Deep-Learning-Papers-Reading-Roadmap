"""Compare a policy surrogate with exact returns in a two-step repeating cycle."""
import hashlib
import json
from math import log
from pathlib import Path


def bernoulli_kl(old, new):
    if not (0 < old < 1 and 0 < new < 1):
        raise ValueError("Use full-support Bernoulli policies")
    return old * log(old / new) + (1 - old) * log((1 - old) / (1 - new))


def value(policy, gamma):
    # Start -> rare (win or lose) or safe (zero) -> start.
    p, q = policy
    cycle_reward = p * q - p * (1 - q)
    return gamma * cycle_reward / (1 - gamma**2)


def compare(old, new, gamma):
    if not 0 <= gamma < 1:
        raise ValueError("Discount must lie in [0, 1)")
    p, q = old
    u, v = new
    start_kl = bernoulli_kl(p, u)
    rare_kl = bernoulli_kl(q, v)
    # Expected old advantages under the candidate actions at start and rare.
    start_adv = gamma * (u - p) * (2 * q - 1)
    rare_adv = 2 * (v - q)
    visits = 1 / (1 - gamma**2)
    return {
        "policy": list(new),
        "surrogate_change": visits * (start_adv + gamma * p * rare_adv),
        "return_change": value(new, gamma) - value(old, gamma),
        "interaction": visits * gamma * (u - p) * rare_adv,
        "kl_start": start_kl, "kl_rare": rare_kl,
        "mean_kl": (start_kl + gamma * p * rare_kl) / (1 + gamma),
        "max_kl": max(start_kl, rare_kl),
    }


def measure():
    old = (0.001, 0.9)
    candidate = (0.01, 0.2)
    gamma, budget, tol = 0.9, 0.01, 1e-12
    policies = {"unchanged": old, "start_only": (candidate[0], old[1]),
                "rare_only": (old[0], candidate[1]), "both": candidate}
    rows = {name: compare(old, policy, gamma) for name, policy in policies.items()}
    both = rows["both"]
    passed = (
        all(abs(r["return_change"] - r["surrogate_change"] - r["interaction"]) <= tol
            for r in rows.values())
        and all(abs(rows[k]["return_change"] - rows[k]["surrogate_change"]) <= tol
                for k in ("unchanged", "start_only", "rare_only"))
        and both["mean_kl"] < budget < both["max_kl"]
        and both["surrogate_change"] > tol and both["return_change"] < -tol
    )
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None, "gamma": gamma, "budget": budget, "tolerance": tol,
        "old_policy": list(old), "reported_decimals": 12,
        "cases": {k: {field: round(x, 12) if isinstance(x, float) else x
                      for field, x in row.items()} for k, row in rows.items()},
        "passed": passed,
    }


if __name__ == "__main__":
    result = measure()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

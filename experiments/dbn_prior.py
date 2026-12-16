"""Enumerate a binary latent model before and after fitting its prior."""
import hashlib
import json
from math import log
from pathlib import Path

DATA = (0.25, 0.75)
# Rows are hidden states, columns are observations.
DECODER = ((0.8, 0.2), (0.2, 0.8))


def evaluate(prior_one, recognition):
    prior = (1 - prior_one, prior_one)
    bound = 0.0
    likelihood = 0.0
    for x, frequency in enumerate(DATA):
        q = (1 - recognition[x], recognition[x])
        joint = [prior[h] * DECODER[h][x] for h in (0, 1)]
        likelihood += frequency * log(sum(joint))
        bound += frequency * sum(q[h] * log(joint[h] / q[h]) for h in (0, 1))
    return {"prior_one": round(prior_one, 12), "bound": round(bound, 12),
            "log_likelihood": round(likelihood, 12)}


def compare(recognition):
    fitted = sum(weight * prob for weight, prob in zip(DATA, recognition, strict=True))
    return {"q_one_given_x": list(recognition),
            "before": evaluate(0.5, recognition),
            "after": evaluate(fitted, recognition)}


def measure():
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None,
        "data": list(DATA),
        "decoder": [list(row) for row in DECODER],
        "initially_exact": compare((0.2, 0.8)),
        "uninformative": compare((0.35, 0.35)),
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

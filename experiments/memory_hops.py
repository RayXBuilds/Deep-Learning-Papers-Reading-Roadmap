"""Measure how a first memory read changes the odds of the next read."""
from hashlib import sha256
import json
from math import log
from pathlib import Path

from pointer_readout import probabilities


def read(query, keys, values):
    scores = [sum(a * b for a, b in zip(query, key)) for key in keys]
    weights = probabilities(scores)
    output = [sum(p * value[j] for p, value in zip(weights, values))
              for j in range(len(query))]
    return weights, output


def measure():
    query = (log(3), 0)
    keys = [(1, 0), (0, 1)]
    runs = []
    for strength in (0, 1, 2, -2):
        values = [(0, strength * log(3)), (0, 0)]
        first, hint = read(query, keys, values)
        updated = [a + b for a, b in zip(query, hint)]
        second, _ = read(updated, keys, values)
        runs.append({"strength": strength, "values": values, "first_weights": first,
                     "updated_query": updated, "second_weights": second})
    return {"initial_query": query, "keys": keys, "runs": runs}


if __name__ == "__main__":
    directory = Path(__file__).parent
    hashes = {name: sha256((directory / name).read_bytes()).hexdigest()
              for name in ("memory_hops.py", "pointer_readout.py")}
    print(json.dumps({"source_sha256": hashes, **measure()}, indent=2))

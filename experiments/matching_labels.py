"""Compare nearest-example and label-mass predictions on balanced support sets."""
import hashlib
import json
from math import hypot, sqrt
from pathlib import Path

from pointer_readout import probabilities


def classify(query, support):
    scores = [sum(a * b for a, b in zip(query, vector, strict=True))
              / (hypot(*query) * hypot(*vector)) for _, vector in support]
    mass = {}
    for (label, _), weight in zip(support, probabilities(scores), strict=True):
        mass[label] = mass.get(label, 0.0) + weight
    nearest = max(range(len(scores)), key=scores.__getitem__)
    return {"cosines": scores, "nearest": support[nearest][0], "mass": mass,
            "prediction": max(mass, key=mass.get)}


def measure():
    query = (1, 0)
    runs = []
    for b in (0.25, 0.5, 0.75):
        y = sqrt(1 - b * b)
        support = [("A", (1, 0)), ("A", (-1, 0)), ("B", (b, y)), ("B", (b, -y))]
        runs.append({"b": b, "support": support, **classify(query, support)})
    return {"query": query, "runs": runs}


if __name__ == "__main__":
    root = Path(__file__).parent
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in ("matching_labels.py", "pointer_readout.py")}
    print(json.dumps({"source_sha256": hashes, **measure()}, indent=2))

"""Compare region pooling rules with fixed region-by-word inner products."""
import hashlib
import json
from pathlib import Path


def scores(matrix):
    maxima = [max(column) for column in zip(*matrix, strict=True)]
    return {"word_maxima": maxima, "max_sum": sum(maxima),
            "positive_sum": sum(max(0, value) for row in matrix for value in row)}


def measure():
    separate = [[4, -1], [-1, 3]]
    shared = [[2, 2], [0, 0]]
    cases = {"separate": separate, "shared": shared,
             "shared_duplicate": shared + [shared[0]], "negative": [[-2, -4], [-3, -1]]}
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "cases": {name: {"matrix": rows, **scores(rows)}
                                    for name, rows in cases.items()}}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

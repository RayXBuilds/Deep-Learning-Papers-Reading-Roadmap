"""Exact binary RGB controls for the masks in Pixel Recurrent Neural Networks."""
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path

SITES = tuple(product(range(2), range(2), range(3)))


def layer(values, mask):
    """One 3x3 convolution with unit weights, zero padding and one feature per color."""
    if mask not in ("A", "B") or len(values) != len(SITES):
        raise ValueError("Expected an A/B mask and a 2x2 RGB input")
    result = []
    for y, x, color in SITES:
        value = 0
        for (r, c, channel), source in zip(SITES, values, strict=True):
            # On a 2x2 grid every spatial offset is in the 3x3 kernel.
            earlier_pixel = r < y or (r == y and c < x)
            same_pixel = r == y and c == x
            allowed = channel < color or (mask == "B" and channel == color)
            if earlier_pixel or (same_pixel and allowed):
                value += source
        result.append(value)
    return result


def stack(values, order):
    for mask in order:
        values = layer(values, mask)
    return values


def dependencies(order):
    # Impulse responses give input-to-output coefficients because the stack is linear.
    columns = [stack([int(i == j) for i in range(len(SITES))], order)
               for j in range(len(SITES))]
    return [[j for j, weight in enumerate(row) if weight] for row in zip(*columns)]


def joint_mass(inputs):
    """Return the exact sum of products. Each factor has denominator four."""
    n = len(inputs)
    total = 0
    for bits in product((0, 1), repeat=n):
        numerator = 1
        for k, sources in enumerate(inputs):
            prefer_one = any(bits[i] for i in sources)
            numerator *= 3 if bits[k] == prefer_one else 1
        total += numerator
    return Fraction(total, 4**n)


def evaluate(order):
    inputs = dependencies(order)
    return {"inputs": inputs,
            "self_links": sum(i in row for i, row in enumerate(inputs)),
            "future_links": sum(j > i for i, row in enumerate(inputs) for j in row),
            "missing_past": sum(j not in row for i, row in enumerate(inputs) for j in range(i)),
            "mass": str(joint_mass(inputs))}


def measure():
    cases = {key: evaluate(key) for key in ("AB", "AA", "BB")}
    passed = (all(row["future_links"] == 0 for row in cases.values())
              and all(cases[k]["mass"] == "1" and cases[k]["self_links"] == 0
                      for k in ("AB", "AA"))
              and cases["AB"]["missing_past"] == 0 and cases["AA"]["missing_past"] == 11
              and cases["BB"]["self_links"] == 12 and Fraction(cases["BB"]["mass"]) > 1)
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "shape": [2, 2, 3], "seed": None, "image_count": 2**len(SITES),
            "cases": cases, "passed": passed}


if __name__ == "__main__":
    result = measure()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

"""Exact single-window controls for DRAW (ICML 2015), equations 27 and 29."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path


def filters(centers=(0, 2)):
    # sigma^2 = 1 / (2 log 2), so the Gaussian is 2^(-distance^2).
    rows = []
    for center in centers:
        weights = [Fraction(1, 2**((p - center)**2)) for p in range(3)]
        rows.append([w / sum(weights) for w in weights])
    return rows


def transpose(a):
    return list(zip(*a, strict=True))


def project(x, fy, fx, gain):
    """Compute gain * fy @ x @ fx.T without array dependencies."""
    def dot(a, b):
        return sum(i * j for i, j in zip(a, b, strict=True))

    intermediate = [[dot(row, f) for f in fx] for row in x]
    return [[gain * dot(f, col) for col in transpose(intermediate)] for f in fy]


def read(x, fy, fx, gain=1):
    return project(x, fy, fx, gain)


def write(patch, fy, fx, gain=1):
    return project(patch, transpose(fy), transpose(fx), Fraction(1, gain))


def total(x):
    return sum(map(sum, x))


def measure():
    f = filters()
    ones = [[1] * 3 for _ in range(3)]
    a = [[0, 1, 0] for _ in range(3)]
    b = [[Fraction(8, 17), 0, Fraction(8, 17)] for _ in range(3)]
    flat = read(ones, f, f)
    back = write(flat, f, f)
    left, right = read(a, f, f), read(b, f, f)
    shifted = filters((0, 1))
    separate = [read(x, f, shifted)[0][1] for x in (a, b)]
    gain_two = write(read(ones, f, f, 2), f, f, 2)
    passed = (flat == [[1, 1], [1, 1]] and total(back) == 4
              and back[1][1] == Fraction(256, 625) and back != ones
              and gain_two == back and a != b
              and left == right == [[Fraction(8, 25)] * 2] * 2
              and separate == [Fraction(1, 2), Fraction(4, 17)])
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "filters": f, "flat_read": flat, "flat_writeback": back,
            "gain_two_matches": gain_two == back, "total_before": total(ones),
            "total_after": total(back), "inputs": [a, b], "patches": [left, right],
            "shifted_x_centers": [0, 1], "second_column": separate, "passed": passed}


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, default=str, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

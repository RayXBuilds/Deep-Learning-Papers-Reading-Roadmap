"""Fit a scalar linear reconstruction head on an exact, finite noise distribution."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


def fit(amplitude, noise):
    pairs = [(s * amplitude, s * amplitude + n * noise)
             for s, n in product((-1, 1), repeat=2)]
    # Least-squares slope through the origin for clean targets and noisy inputs.
    gain = sum(x * y for x, y in pairs) / sum(y * y for _, y in pairs)

    def risk(weight):
        return sum((weight * y - x) ** 2 for x, y in pairs) / len(pairs)

    return {"amplitude": amplitude, "noise_amplitude": noise, "gain": gain,
            "identity_mse": risk(1), "denoising_mse": risk(gain),
            "correct_sign_count": sum(x * gain * y > 0 for x, y in pairs),
            "pairs": pairs}


def measure():
    return {"runs": [fit(a, 0.5) for a in (1.0, 0.25)],
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

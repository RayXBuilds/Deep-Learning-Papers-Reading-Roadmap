"""Compare independent crop inference with a shared 1-D feature map."""
import hashlib
import json
from pathlib import Path


def features(signal):
    return [max(0, right - left + 1) for left, right in zip(signal, signal[1:])]


def classify(hidden):
    return hidden[0] - 2 * hidden[1] + 3 * hidden[2] - 1


def compare(signal):
    crops = []
    crop_evaluations = 0
    for start in range(len(signal) - 3):
        hidden = features(signal[start:start + 4])
        crop_evaluations += len(hidden)
        crops.append(classify(hidden))

    shared = features(signal)
    dense = [classify(shared[start:start + 3]) for start in range(len(shared) - 2)]
    return {"crop_scores": crops, "dense_scores": dense,
            "crop_feature_evaluations": crop_evaluations,
            "shared_feature_evaluations": len(shared)}


def measure():
    signal = [2, 0, 3, 1, 4, 4, 2, 5]
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "signal": signal, **compare(signal)}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

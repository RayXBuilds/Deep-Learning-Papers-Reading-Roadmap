"""Check function preservation and a readout-only SGD step after widening."""
import hashlib
import json
from collections import Counter
from pathlib import Path


def widen(model, mapping, *, split=True):
    incoming, outgoing = model
    counts = Counter(mapping)
    if len(incoming) != len(outgoing) or set(counts) != set(range(len(incoming))):
        raise ValueError("Every original unit must have at least one copy")
    return ([incoming[i] for i in mapping],
            [outgoing[i] / counts[i] if split else outgoing[i] for i in mapping])


def features(incoming, x):
    return [max(0, w * x) for w in incoming]


def predict(model, x):
    incoming, outgoing = model
    return sum(h * v for h, v in zip(features(incoming, x), outgoing, strict=True))


def step(model, x, target, rates):
    incoming, outgoing = model
    error = predict(model, x) - target
    return incoming, [v - rate * error * h for v, rate, h in
                      zip(outgoing, rates, features(incoming, x), strict=True)]


def measure():
    teacher = ([1, -1], [6, -2])
    mapping = [0, 1, 0, 0, 1]
    counts = Counter(mapping)
    student = widen(teacher, mapping)
    naive = widen(teacher, mapping, split=False)
    probes = [-2, -1, 0, 1, 2]
    models = {"teacher": teacher, "split": student, "naive": naive}
    outputs = {name: [predict(model, x) for x in probes] for name, model in models.items()}
    errors = {name: max(abs(a - b) for a, b in zip(values, outputs["teacher"], strict=True))
              for name, values in outputs.items()}

    x, target, rate = 1, 0, 1 / 8
    updates = {
        "teacher": step(teacher, x, target, [rate] * len(teacher[0])),
        "split": step(student, x, target, [rate] * len(mapping)),
        "adjusted": step(student, x, target, [rate / counts[i] for i in mapping]),
    }
    after = {name: predict(model, x) for name, model in updates.items()}
    tol = 1e-12
    passed = (errors["split"] <= tol and errors["naive"] > tol
              and abs(after["split"] - after["teacher"]) > tol
              and abs(after["adjusted"] - after["teacher"]) <= tol)
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None, "teacher_in": teacher[0], "teacher_out": teacher[1],
        "mapping": mapping, "split_out": student[1], "probes": probes,
        "outputs": outputs, "max_abs_error": errors,
        "readout_sgd": {"x": x, "target": target, "rate": rate, "after": after},
        "tolerance": tol, "passed": passed,
    }


if __name__ == "__main__":
    result = measure()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

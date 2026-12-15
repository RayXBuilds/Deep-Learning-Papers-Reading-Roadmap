"""Compare one-dimensional PCA with a fitted two-ReLU decoder on a V curve."""
import hashlib
import json
from pathlib import Path
from statistics import mean


def fit(points):
    # Symmetry makes the two coordinate axes the principal directions.
    mean_x = mean(x for x, y in points)
    mean_y = mean(y for x, y in points)
    var_x = mean((x - mean_x) ** 2 for x, y in points)
    var_y = mean((y - mean_y) ** 2 for x, y in points)
    cov = mean((x - mean_x) * (y - mean_y) for x, y in points)
    if cov != 0 or var_x <= var_y:
        raise ValueError("This experiment requires a unique horizontal principal axis")

    # With the hinge at zero, the two ReLU columns have disjoint support.
    slopes = []
    for direction in (1, -1):
        column = [max(0, direction * x) for x, y in points]
        numerator = sum(h * y for h, (x, y) in zip(column, points))
        slopes.append(numerator / sum(h * h for h in column))
    return {"variances": [var_x, var_y], "covariance": cov,
            "pca_height": mean_y, "relu_slopes": slopes}


def measure():
    train = [(x, abs(x)) for x in (-2, -1, 0, 1, 2)]
    test = [(x, abs(x)) for x in (-1.5, -0.5, 0.5, 1.5)]
    model = fit(train)
    positive, negative = model["relu_slopes"]
    rows = []
    for x, y in test:
        height = positive * max(0, x) + negative * max(0, -x)
        rows.append({"code": x, "true_y": y, "relu_y": height,
                     "pca_error": (model["pca_height"] - y) ** 2,
                     "relu_error": (height - y) ** 2})
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": None, "training_points": [list(point) for point in train],
        "model": model, "test": rows,
        "pca_mean_squared_distance": mean(row["pca_error"] for row in rows),
        "relu_mean_squared_distance": mean(row["relu_error"] for row in rows),
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

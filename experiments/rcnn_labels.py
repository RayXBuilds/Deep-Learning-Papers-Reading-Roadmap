"""Compare the two R-CNN training label rules on nested candidate boxes."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path


def labels(overlap, annotated):
    fine_tune = "object" if overlap >= Fraction(1, 2) else "background"
    if annotated:
        return fine_tune, "positive"
    return fine_tune, "negative" if overlap < Fraction(3, 10) else "ignore"


def measure():
    # Each rectangle shares the annotated box's left edge, top and height.
    rows = []
    for width in range(1, 11):
        annotated = width == 10
        overlap = Fraction(width * 10, 100)
        fine_tune, svm = labels(overlap, annotated)
        rows.append({"width": width, "annotated": annotated, "iou": str(overlap),
                     "fine_tune": fine_tune, "svm": svm})
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "ground_truth_size": [10, 10], "seed": None, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

"""Evaluate the FCNT branch switch on nonnegative, synthetic 1-D heat maps."""
from hashlib import sha256
import json
from pathlib import Path


def locate(general, specific, regions):
    def best_region(heat):
        return max(regions, key=lambda cells: sum(heat[i] for i in cells))

    g = best_region(general)
    s = best_region(specific)
    inside = sum(general[i] for i in g)
    if inside <= 0:
        raise ValueError("the selected region must have positive response")
    outside = sum(general) - inside
    use_specific = outside / inside >= 0.2
    return {"general": g[0], "specific": s[0], "outside_inside": outside / inside,
            "branch": "S" if use_specific else "G", "chosen": (s if use_specific else g)[0]}


def measure():
    regions = [(0, 1), (2, 3), (4, 5)]
    cases = [
        ("isolated", [6, 4, 1, 0, 0, 0], [2, 2, 4, 3, 0, 0], 0),
        ("competing_peak", [5, 4, 6, 4, 0, 0], [5, 4, 1, 1, 0, 0], 0),
        ("diffuse_at_threshold", [6, 4, 0.5, 0.5, 0.5, 0.5], [2, 2, 4, 3, 0, 0], 0),
    ]
    rows = []
    for name, general, specific, truth in cases:
        result = locate(general, specific, regions)
        rows.append({"case": name, "G": general, "S": specific, "truth": truth,
                     **result, "position_error": abs(result["chosen"] - truth)})
    return {"regions": regions, "runs": rows,
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

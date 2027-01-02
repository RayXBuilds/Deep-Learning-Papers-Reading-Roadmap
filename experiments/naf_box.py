"""Compare the NAF peak, coordinate clipping and a bounded two-action grid."""
import hashlib
import json
from itertools import product
from pathlib import Path


def score(action, mu, coupling):
    """V=2, L=[[1,0],[coupling,1]]. Apply L transpose to the displacement."""
    dx, dy = (a - m for a, m in zip(action, mu, strict=True))
    return 2 - ((dx + coupling * dy)**2 + dy**2) / 2


def sweep(mu, coupling, resolution=16):
    grid = [i / resolution for i in range(-resolution, resolution + 1)]
    clipped = [min(1, max(-1, m)) for m in mu]
    values = {a: score(a, mu, coupling) for a in product(grid, repeat=2)}
    best = max(values, key=values.get)
    return {"mu": list(mu), "coupling": coupling, "peak_q": score(mu, mu, coupling),
            "clipped": clipped, "clipped_q": score(clipped, mu, coupling),
            "grid_best": list(best), "grid_q": values[best],
            "maximizers": sum(v == values[best] for v in values.values())}


def measure():
    rows = [sweep((0.5, 0), 1), sweep((1.5, 0), 0), sweep((1.5, 0), 1)]
    checks = {
        "unique": all(r["peak_q"] == 2 and r["maximizers"] == 1 for r in rows),
        "feasible": rows[0]["grid_best"] == rows[0]["mu"] and rows[0]["grid_q"] == 2,
        "diagonal": rows[1]["grid_best"] == [1, 0] == rows[1]["clipped"]
                    and rows[1]["grid_q"] == 15/8,
        "coupled": rows[2]["grid_best"] == [1, 0.25] and rows[2]["grid_q"] == 31/16,
        "clipping_loss": rows[2]["grid_q"] - rows[2]["clipped_q"] == 1/16,
    }
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "bounds_per_axis": [-1, 1], "step": 1/16, "V": 2,
            "rows": rows, "checks": checks, "passed": all(checks.values())}


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

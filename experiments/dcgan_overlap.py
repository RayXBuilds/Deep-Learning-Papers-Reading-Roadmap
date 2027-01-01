"""Check spatial coverage and weighted sums of a stride-two transposed convolution."""
import hashlib
import json
from pathlib import Path


def scatter(image, kernel):
    """Square single-channel input and kernel, stride 2, padding 1, no bias."""
    n, k = len(image), len(kernel)
    side = (n - 1) * 2 - 2 + k
    out = [[0] * side for _ in range(side)]
    for i in range(n):
        for j in range(n):
            for u in range(k):
                for v in range(k):
                    y, x = 2 * i + u - 1, 2 * j + v - 1
                    if 0 <= y < side and 0 <= x < side:
                        out[y][x] += image[i][j] * kernel[u][v]
    return out


def analyze(kernel):
    image = [[1] * 5 for _ in range(5)]
    output = scatter(image, kernel)
    phase = [[output[2 + i][2 + j] for j in range(2)] for i in range(2)]
    periodic = all(output[y][x] == phase[y % 2][x % 2]
                   for y in range(2, 6) for x in range(2, 6))
    return {"kernel": kernel, "kernel_sum": sum(map(sum, kernel)), "side": len(output),
            "corner": output[0][0], "phase": phase, "periodic": periodic}


def measure():
    even = [[1] * 4 for _ in range(4)]
    odd = [[1] * 3 for _ in range(3)]
    changed = [row[:] for row in even]
    changed[1][1], changed[1][2] = 2, 0
    base, control, shifted = map(analyze, (even, odd, changed))
    passed = (all(r["periodic"] for r in (base, control, shifted))
              and base["side"] == shifted["side"] == 10 and control["side"] == 9
              and base["phase"] == [[4, 4], [4, 4]] and base["corner"] == 1
              and control["phase"] == [[1, 2], [2, 4]]
              and shifted["phase"] == [[5, 3], [4, 4]]
              and base["kernel_sum"] == shifted["kernel_sum"] == 16)
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "input": "5x5 ones", "stride": 2, "padding": 1,
            "crop": "[2:6, 2:6]", "uniform4": base, "uniform3": control,
            "changed4": shifted, "passed": passed}


if __name__ == "__main__":
    result = measure()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

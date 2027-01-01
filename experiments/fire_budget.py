"""Count dense convolution parameters and nominal MACs for SqueezeNet v1.0."""
import hashlib
import json
from pathlib import Path


def layer(side, *kernels):
    """Each kernel group is (kernel width, input channels, output channels)."""
    weights = sum(k * k * c * n for k, c, n in kernels)
    biases = sum(n for _, _, n in kernels)
    return {"side": side, "weights": weights, "biases": biases,
            "parameters": weights + biases, "macs": weights * side**2}


def fire(side, channels, squeeze, small, large):
    if min(side, channels, squeeze, small, large) <= 0:
        raise ValueError("Fire dimensions must be positive")
    return layer(side, (1, channels, squeeze), (1, squeeze, small), (3, squeeze, large))


def architecture():
    # Post-convolution spatial dimensions from Table 1, before any next pooling.
    layers = {"conv1": layer(111, (7, 3, 96))}
    channels = 96
    for i, side in enumerate((55, 55, 55, 27, 27, 27, 27, 13), start=2):
        width = 128 * (i // 2)
        layers[f"fire{i}"] = fire(side, channels, width // 8, width // 2, width // 2)
        channels = width
    layers["conv10"] = layer(13, (1, channels, 1000))
    return layers


def measure():
    layers = architecture()
    total = sum(row["parameters"] for row in layers.values())
    macs = sum(row["macs"] for row in layers.values())
    direct = layer(55, (1, 96, 64), (3, 96, 64))
    sweep = {str(s): fire(55, 96, s, 64, 64) for s in (16, 83, 84, 96)}
    smaller = fire(27, 96, 16, 64, 64)
    passed = (
        total == 1248424 and layers["fire2"] == sweep["16"]
        and sweep["16"]["parameters"] == smaller["parameters"] == 11920
        and smaller["macs"] * 55**2 == sweep["16"]["macs"] * 27**2
        and direct["parameters"] == 61568
        and sweep["83"]["parameters"] < direct["parameters"] < sweep["84"]["parameters"]
        and layers["fire4"]["parameters"] < layers["conv10"]["parameters"]
        and layers["fire4"]["macs"] > layers["conv10"]["macs"])
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed": None, "layers": layers, "parameters": total, "fp32_bytes": total * 4,
            "dense_conv_macs": macs, "direct_branches": direct, "squeeze_sweep": sweep,
            "smaller_map": smaller, "passed": passed}


if __name__ == "__main__":
    report = measure()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

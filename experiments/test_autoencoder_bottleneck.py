import json
import unittest
from pathlib import Path

from autoencoder_bottleneck import fit, measure


class BottleneckTests(unittest.TestCase):
    def test_projection_and_reconstruction(self):
        report = measure()
        self.assertEqual(report["model"]["pca_height"], 6 / 5)
        self.assertEqual([row["relu_y"] for row in report["test"]], [1.5, 0.5, 0.5, 1.5])
        self.assertAlmostEqual(report["pca_mean_squared_distance"], 29 / 100, delta=1e-12)
        self.assertEqual(report["relu_mean_squared_distance"], 0)

    def test_coefficients_come_from_training_points(self):
        model = fit([(-2, 1), (0, 0), (2, 1)])
        self.assertEqual(model["relu_slopes"], [0.5, 0.5])
        with self.assertRaises(ValueError):
            fit([(-1, -1), (0, 0), (1, 1)])

    def test_recorded_result(self):
        path = Path(__file__).parent / "results/autoencoder-bottleneck.json"
        self.assertEqual(json.loads(path.read_text()), measure())

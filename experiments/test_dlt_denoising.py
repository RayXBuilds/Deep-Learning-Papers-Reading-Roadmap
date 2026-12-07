import json
from pathlib import Path
import unittest

from dlt_denoising import fit, measure


class DenoisingTests(unittest.TestCase):
    def test_gain_and_risk(self):
        for row in measure()["runs"]:
            signal = row["amplitude"] ** 2
            noise = row["noise_amplitude"] ** 2
            self.assertAlmostEqual(row["gain"], signal / (signal + noise), delta=1e-12)
            self.assertAlmostEqual(row["denoising_mse"], signal * noise / (signal + noise),
                                   delta=1e-12)
            self.assertEqual(row["identity_mse"], noise)
        self.assertEqual([r["correct_sign_count"] for r in measure()["runs"]], [4, 2])

    def test_noise_free(self):
        self.assertEqual(fit(1, 0)["gain"], 1)
        self.assertEqual(fit(1, 0)["denoising_mse"], 0)

    def test_saved_result(self):
        path = Path(__file__).parent / "results/dlt-denoising.json"
        saved = json.loads(path.read_text())
        actual = json.loads(json.dumps(measure()))
        for recorded, measured in zip(saved["runs"], actual["runs"], strict=True):
            self.assertAlmostEqual(recorded.pop("denoising_mse"),
                                   measured.pop("denoising_mse"), delta=1e-12)
        self.assertEqual(saved, actual)

import json
from pathlib import Path
import unittest

from progressive_columns import fit, measure


class ProgressiveColumnsTests(unittest.TestCase):
    def test_reuse_requires_a_useful_direction(self):
        runs = measure()["runs"]
        for task, residual in (("add", 0), ("interaction", 1)):
            baseline, connected = runs[task]
            self.assertEqual(baseline["new_mse"], [2, 1])
            self.assertEqual(connected["new_mse"], [2, residual])
            self.assertEqual(connected["old_max_drift"], 0)

    def test_lateral_coefficient_can_change_sign(self):
        run = fit(lambda a, b: 2 * b - a, True)
        self.assertEqual(run["weights"], [2, -1])
        self.assertEqual(run["new_mse"][-1], 0)

    def test_recorded_measurement(self):
        record = Path(__file__).parent / "results/progressive-columns.json"
        self.assertEqual(json.loads(record.read_text()), json.loads(json.dumps(measure())))

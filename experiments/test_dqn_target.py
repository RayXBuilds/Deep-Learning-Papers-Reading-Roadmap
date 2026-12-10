import json
import unittest
from pathlib import Path

from dqn_target import measure, trajectory


class TargetCopyTests(unittest.TestCase):
    def test_single_step_copy(self):
        trace = trajectory(1)
        self.assertEqual(trace["values"], [2 * (1 - 0.75 ** k) for k in range(1, 7)])
        self.assertEqual(trace["target_changes"], 5)

    def test_three_step_copy(self):
        trace = trajectory(3)
        self.assertEqual(trace["targets"], [1] * 3 + [1.4375] * 3)
        self.assertEqual(trace["values"][-1], 1.4375 + (0.875 - 1.4375) / 8)
        self.assertEqual(trace["target_changes"], 1)

    def test_terminal(self):
        for period in (1, 3):
            self.assertEqual(trajectory(period, True)["values"],
                             [1 - 0.5 ** k for k in range(1, 7)])

    def test_saved_measurement(self):
        path = Path(__file__).parent / "results/dqn-target.json"
        self.assertEqual(json.loads(path.read_text()), measure())

import json
from pathlib import Path
import unittest

from fcnt_switch import locate, measure


class FCNTSwitchTests(unittest.TestCase):
    def test_decisions_and_threshold(self):
        rows = measure()["runs"]
        self.assertEqual([r["outside_inside"] for r in rows], [0.1, 0.9, 0.2])
        self.assertEqual([r["branch"] for r in rows], ["G", "S", "S"])
        self.assertEqual([r["position_error"] for r in rows], [0, 0, 2])

    def test_scale_and_zero_response(self):
        data = measure()
        for row in data["runs"]:
            scaled = locate([4 * x for x in row["G"]], row["S"], data["regions"])
            self.assertEqual(scaled["chosen"], row["chosen"])
            self.assertEqual(scaled["outside_inside"], row["outside_inside"])
        with self.assertRaises(ValueError):
            locate([0, 0], [1, 2], [(0,), (1,)])

    def test_recorded_result(self):
        path = Path(__file__).parent / "results/fcnt-switch.json"
        self.assertEqual(json.loads(path.read_text()), json.loads(json.dumps(measure())))

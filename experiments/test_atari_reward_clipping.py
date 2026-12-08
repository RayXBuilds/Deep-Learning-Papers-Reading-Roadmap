import json
from pathlib import Path
import unittest

from atari_reward_clipping import discounted, measure


class RewardClippingTests(unittest.TestCase):
    def test_action_values_and_reversal(self):
        runs = measure()["runs"]
        for row in runs:
            p = row["wins_of_eight"] / 8
            self.assertEqual(row["raw"]["lottery"], 4 * p)
            self.assertEqual(row["clipped"]["lottery"], p)
            self.assertEqual(row["clipped"]["delayed"], 0.75)
        self.assertEqual(runs[1]["raw"]["greedy_actions"], ["lottery"])
        self.assertEqual(runs[1]["clipped"]["greedy_actions"], ["delayed"])
        self.assertEqual(runs[2]["clipped"]["greedy_actions"], ["lottery", "delayed"])

    def test_clip_each_reward_before_discounting(self):
        self.assertEqual(discounted([-3, 0, 8], 0.5, True), -0.75)
        self.assertEqual(discounted([-3, 0, 8], 0.5, False), -1)

    def test_recorded_result(self):
        path = Path(__file__).parent / "results/atari-reward-clipping.json"
        self.assertEqual(json.loads(path.read_text()), measure())

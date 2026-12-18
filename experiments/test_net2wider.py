import json
import unittest
from pathlib import Path

from net2wider import measure, predict, step, widen


class Net2WiderTest(unittest.TestCase):
    def test_reordered_unequal_groups(self):
        model = ([1, -1], [6, -2])
        wider = widen(model, [1, 0, 0, 1, 0])
        self.assertEqual(wider, ([-1, 1, 1, -1, 1], [-1, 2, 2, -1, 2]))
        self.assertEqual([predict(wider, x) for x in (-3, 0, 3)], [-6, 0, 18])
        self.assertEqual(predict(widen(model, [0, 0, 1], split=False), 2), 24)

    def test_mapping_requires_coverage(self):
        for mapping in ([0, 0], [0, 1, 2], []):
            with self.assertRaises(ValueError):
                widen(([1, -1], [6, -2]), mapping)

    def test_negative_input_only_updates_second_group(self):
        wider = widen(([1, -1], [6, -2]), [0, 1, 1])
        self.assertEqual(step(wider, -2, 0, [0.125] * 3)[1], [6, 0, 0])
        self.assertEqual(step(wider, -2, 0, [0.125, 0.0625, 0.0625])[1], [6, -0.5, -0.5])

    def test_record_and_hand_calculation(self):
        record = measure()
        self.assertTrue(record["passed"])
        self.assertEqual(record["max_abs_error"]["naive"], 24)
        self.assertEqual(record["readout_sgd"]["after"],
                         {"teacher": 5.25, "split": 3.75, "adjusted": 5.25})
        path = Path(__file__).parent / "results" / "net2wider.json"
        self.assertEqual(record, json.loads(path.read_text(encoding="utf-8")))
